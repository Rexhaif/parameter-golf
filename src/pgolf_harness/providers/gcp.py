from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from rich.console import Console

from ..core import HarnessError, MAIN_BRANCH, RUNPOD_IMAGE, RepoPaths, iso_now, read_file_from_branch, run_command, write_json
from ..models import GcpConfig, GcpPreset, RunRecord
from ..runs import append_event, finalize_metrics, save_run_record
from ..ui import RunMonitor
from .base import Provider, RunRequest


class CapacityError(HarnessError):
    """Raised when a zone has no capacity and the provider should fall back."""


class GcpProvider(Provider):
    name = "gcp"

    def __init__(self, *, repo_root: Path, repo_paths: RepoPaths, config: GcpConfig) -> None:
        self.repo_root = repo_root
        self.repo_paths = repo_paths
        self.config = config

    def launch(self, request: RunRequest, *, console: Console, monitor: RunMonitor | None) -> dict[str, object]:
        preset_name = request.record.preset.split(":", 1)[1] if ":" in request.record.preset else request.record.preset
        try:
            preset = self.config.presets[preset_name]
        except KeyError as exc:
            raise HarnessError(f"Unknown GCP preset {request.record.preset!r}.") from exc

        if request.dry_run:
            provider_data = self._plan_provider_data(request.record, preset, zone=request.requested_zone or preset.zones[0])
            write_json(request.run_paths.provider_json, provider_data)
            request.record.status = "dry-run"
            save_run_record(request.run_paths, request.record)
            append_event(request.run_paths.events_jsonl, "provider.dry_run", "Prepared a dry-run GCP launch.", provider=provider_data)
            return provider_data

        zones = [request.requested_zone] if request.requested_zone else list(preset.zones)
        last_error: Exception | None = None
        for zone in zones:
            try:
                return self._launch_in_zone(request, preset=preset, zone=zone, console=console, monitor=monitor)
            except CapacityError as exc:
                last_error = exc
                append_event(request.run_paths.events_jsonl, "provider.capacity", str(exc), zone=zone)
                if monitor is not None:
                    monitor.set_status("Zone exhausted", f"{zone}: {exc}")
                continue
            except Exception as exc:
                last_error = exc
                raise
        if last_error is not None:
            raise last_error
        raise HarnessError("No zones were available for the requested preset.")

    def _launch_in_zone(
        self,
        request: RunRequest,
        *,
        preset: GcpPreset,
        zone: str,
        console: Console,
        monitor: RunMonitor | None,
    ) -> dict[str, object]:
        record = request.record
        run_paths = request.run_paths
        record.status = "launching"
        record.started_at = iso_now()
        record.selected_zone = zone
        record.launch_command = record.launch_command.format(nproc_per_node=preset.nproc_per_node)
        save_run_record(run_paths, record)

        instance_name = self._instance_name(record)
        disk_name = self._disk_name(record.variant, zone)
        provider_data = self._plan_provider_data(record, preset, zone=zone)
        provider_data["instance_name"] = instance_name
        provider_data["disk_name"] = disk_name
        write_json(run_paths.provider_json, provider_data)
        append_event(run_paths.events_jsonl, "provider.launching", "Launching GCP run.", provider=provider_data)

        created_instance = False
        bundle_tar: Path | None = None
        remote_root = f"/tmp/pgolf-{record.run_id}"
        try:
            if monitor is not None:
                monitor.set_status("Ensuring cache disk", f"{zone} / {disk_name}")
            self._ensure_cache_disk(zone=zone, disk_name=disk_name)

            if monitor is not None:
                monitor.set_status("Creating VM", f"{zone} / {instance_name}")
            self._create_instance(zone=zone, instance_name=instance_name, disk_name=disk_name, preset=preset)
            created_instance = True

            if monitor is not None:
                monitor.set_status("Waiting for VM", f"{zone} / startup ready")
            self._wait_for_ready(zone=zone, instance_name=instance_name, timeout_seconds=self.config.startup_timeout_seconds)

            bundle_tar = self._build_bundle(record=record, run_paths=run_paths, preset=preset)
            if monitor is not None:
                monitor.set_status("Uploading bundle", bundle_tar.name)
            self._upload_bundle(zone=zone, instance_name=instance_name, bundle_tar=bundle_tar, remote_root=remote_root)

            if monitor is not None:
                monitor.set_status("Preparing runtime", RUNPOD_IMAGE)
            self._ssh_run(zone=zone, instance_name=instance_name, command=f"bash {shlex.quote(remote_root)}/remote_setup.sh")

            if monitor is not None:
                monitor.set_status("Collecting host metadata", zone)
            provider_data["container_repo_digest"] = self._container_repo_digest(zone=zone, instance_name=instance_name)
            provider_data["host_gpus"] = self._host_gpu_info(zone=zone, instance_name=instance_name)
            write_json(run_paths.provider_json, provider_data)

            if monitor is not None:
                monitor.set_status("Training", record.launch_command)
            record.status = "running"
            save_run_record(run_paths, record)
            append_event(run_paths.events_jsonl, "provider.running", "Starting remote training.", zone=zone)
            self._stream_training(
                zone=zone,
                instance_name=instance_name,
                command=f"bash {shlex.quote(remote_root)}/remote_run.sh",
                stdout_path=run_paths.stdout_log,
                monitor=monitor,
            )

            if monitor is not None:
                monitor.set_status("Collecting artifacts", "train.log and telemetry")
            self._collect_artifacts(
                zone=zone,
                instance_name=instance_name,
                record=record,
                run_paths=run_paths,
                remote_root=remote_root,
            )
            train_log_text = run_paths.train_log.read_text(encoding="utf-8")
            metrics = finalize_metrics(run_paths, train_log_text)
            provider_data["metrics_snapshot"] = {
                "final_val_loss": metrics.get("final", {}).get("val_loss"),
                "final_val_bpb": metrics.get("final", {}).get("val_bpb"),
                "submission_size_bytes": metrics.get("submission_size_bytes"),
            }
            write_json(run_paths.provider_json, provider_data)
            record.status = "succeeded"
            record.finished_at = iso_now()
            record.error = None
            save_run_record(run_paths, record)
            append_event(run_paths.events_jsonl, "provider.succeeded", "Remote training completed successfully.", zone=zone)
            return provider_data
        except Exception as exc:
            record.status = "failed"
            record.finished_at = iso_now()
            record.error = str(exc)
            save_run_record(run_paths, record)
            append_event(run_paths.events_jsonl, "provider.failed", str(exc), zone=zone)
            try:
                if created_instance:
                    self._collect_artifacts(
                        zone=zone,
                        instance_name=instance_name,
                        record=record,
                        run_paths=run_paths,
                        remote_root=remote_root,
                        best_effort=True,
                    )
                    if run_paths.train_log.exists():
                        finalize_metrics(run_paths, run_paths.train_log.read_text(encoding="utf-8"))
            except Exception:
                pass
            if self._is_capacity_error(exc):
                raise CapacityError(str(exc)) from exc
            raise
        finally:
            if bundle_tar is not None and bundle_tar.exists():
                bundle_tar.unlink(missing_ok=True)
            if created_instance and not request.keep_vm:
                try:
                    if monitor is not None:
                        monitor.set_status("Deleting VM", instance_name)
                    self._delete_instance(zone=zone, instance_name=instance_name)
                except Exception as exc:
                    append_event(run_paths.events_jsonl, "provider.delete_failed", str(exc), zone=zone)

    def _plan_provider_data(self, record: RunRecord, preset: GcpPreset, *, zone: str) -> dict[str, object]:
        return {
            "provider": "gcp",
            "project": self.config.project,
            "zone": zone,
            "machine_type": preset.machine_type,
            "provisioning_model": preset.provisioning_model,
            "nproc_per_node": preset.nproc_per_node,
            "max_run_duration": preset.max_run_duration,
            "container_image": self.config.container_image,
            "cache_mount_host": self.config.cache_mount_host,
            "cache_mount_container": self.config.cache_mount_container,
            "variant": record.variant,
            "train_shards": record.train_shards,
        }

    def _instance_name(self, record: RunRecord) -> str:
        stem = f"pgolf-{record.hypothesis_slug[:16]}-{record.run_id}".lower()
        cleaned = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in stem)
        return cleaned[:63].strip("-")

    def _disk_name(self, variant: str, zone: str) -> str:
        base = f"pgolf-cache-{variant}-{zone}"
        cleaned = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in base.lower())
        return cleaned[:63].strip("-")

    def _startup_script(self) -> str:
        return "\n".join(
            [
                "#!/bin/bash",
                "set -euxo pipefail",
                "exec > >(tee -a /var/log/pgolf-startup.log) 2>&1",
                "export DEBIAN_FRONTEND=noninteractive",
                "apt-get update",
                "apt-get install -y ca-certificates curl gnupg docker.io",
                "if ! command -v nvidia-ctk >/dev/null 2>&1; then",
                "  install -m 0755 -d /usr/share/keyrings /etc/apt/sources.list.d",
                "  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg",
                "  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' > /etc/apt/sources.list.d/nvidia-container-toolkit.list",
                "  apt-get update",
                "  apt-get install -y nvidia-container-toolkit",
                "  nvidia-ctk runtime configure --runtime=docker",
                "fi",
                "systemctl enable --now docker",
                "DEVICE=/dev/disk/by-id/google-pgolf-cache",
                "for i in $(seq 1 60); do",
                "  if [ -e \"$DEVICE\" ]; then break; fi",
                "  sleep 2",
                "done",
                "mkdir -p /mnt/pgolf-cache",
                "if ! blkid \"$DEVICE\" >/dev/null 2>&1; then",
                "  mkfs.ext4 -F \"$DEVICE\"",
                "fi",
                "if ! mountpoint -q /mnt/pgolf-cache; then",
                "  mount -o discard,defaults \"$DEVICE\" /mnt/pgolf-cache",
                "fi",
                "chmod 0777 /mnt/pgolf-cache",
                "echo PGOLF_STARTUP_READY",
                "",
            ]
        )

    def _ensure_cache_disk(self, *, zone: str, disk_name: str) -> None:
        describe = run_command(
            [
                "gcloud",
                "compute",
                "disks",
                "describe",
                disk_name,
                "--project",
                self.config.project,
                "--zone",
                zone,
            ],
            check=False,
        )
        if describe.returncode == 0:
            return
        run_command(
            [
                "gcloud",
                "compute",
                "disks",
                "create",
                disk_name,
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--size",
                f"{self.config.cache_disk_size_gb}GB",
                "--type",
                self.config.cache_disk_type,
            ]
        )

    def _create_instance(self, *, zone: str, instance_name: str, disk_name: str, preset: GcpPreset) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(self._startup_script())
            startup_path = Path(handle.name)
        try:
            completed = run_command(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "create",
                    instance_name,
                    "--project",
                    self.config.project,
                    "--zone",
                    zone,
                    "--machine-type",
                    preset.machine_type,
                    "--provisioning-model",
                    preset.provisioning_model,
                    "--maintenance-policy",
                    "TERMINATE",
                    "--instance-termination-action",
                    "DELETE",
                    "--no-restart-on-failure",
                    "--max-run-duration",
                    preset.max_run_duration,
                    "--image-family",
                    self.config.image_family,
                    "--image-project",
                    self.config.image_project,
                    "--no-address",
                    "--disk",
                    f"name={disk_name},device-name=pgolf-cache,mode=rw,boot=no,auto-delete=no",
                    "--metadata-from-file",
                    f"startup-script={startup_path}",
                ],
                check=False,
            )
        finally:
            startup_path.unlink(missing_ok=True)
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "instance create failed"
            if self._is_capacity_error(message):
                raise CapacityError(message)
            raise HarnessError(message)

    def _wait_for_ready(self, *, zone: str, instance_name: str, timeout_seconds: int) -> None:
        deadline = time.time() + timeout_seconds
        command = "sudo test -f /var/log/pgolf-startup.log && grep -q PGOLF_STARTUP_READY /var/log/pgolf-startup.log"
        while time.time() < deadline:
            completed = self._ssh(
                zone=zone,
                instance_name=instance_name,
                command=command,
                check=False,
            )
            if completed.returncode == 0:
                return
            time.sleep(10)
        raise HarnessError(f"Timed out waiting for VM {instance_name} in {zone} to become ready.")

    def _build_bundle(self, *, record: RunRecord, run_paths: RunPaths, preset: GcpPreset) -> Path:
        bundle_root = Path(tempfile.mkdtemp(dir=self.repo_paths.bundle_dir, prefix=f"{record.run_id}-"))
        workspace = bundle_root / "workspace"
        support_data = bundle_root / "support" / "data"
        workspace.mkdir(parents=True, exist_ok=True)
        support_data.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_paths.code_path, workspace / "train_gpt.py")
        (support_data / "cached_challenge_fineweb.py").write_text(
            read_file_from_branch(self.repo_root, MAIN_BRANCH, "data/cached_challenge_fineweb.py"),
            encoding="utf-8",
        )
        (support_data / "tokenizer_specs.json").write_text(
            read_file_from_branch(self.repo_root, MAIN_BRANCH, "data/tokenizer_specs.json"),
            encoding="utf-8",
        )

        dataset_dir = _dataset_dir_for_variant(record.variant)
        tokenizer_path = _tokenizer_path_for_variant(record.variant, cache_mount=self.config.cache_mount_container)
        run_env_lines = [
            "export PYTHONUNBUFFERED=1",
            f"export RUN_ID={shlex.quote(record.run_id)}",
            f"export DATA_PATH={shlex.quote(f'{self.config.cache_mount_container}/bootstrap/data/datasets/{dataset_dir}')}",
            f"export TOKENIZER_PATH={shlex.quote(tokenizer_path)}",
        ]
        for key in sorted(record.env):
            run_env_lines.append(f"export {key}={shlex.quote(record.env[key])}")
        launch_command = f"torchrun --standalone --nproc_per_node={preset.nproc_per_node} train_gpt.py"

        (bundle_root / "remote_setup.sh").write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    'RUN_ROOT="$(cd "$(dirname "$0")" && pwd)"',
                    f"CACHE_HOST={shlex.quote(self.config.cache_mount_host)}",
                    f"CONTAINER_IMAGE={shlex.quote(self.config.container_image)}",
                    f"VARIANT={shlex.quote(record.variant)}",
                    f"TRAIN_SHARDS={record.train_shards}",
                    'sudo mkdir -p "$CACHE_HOST"',
                    'sudo chmod 0777 "$CACHE_HOST"',
                    'mkdir -p "$CACHE_HOST/bootstrap"',
                    'cp -rn "$RUN_ROOT/support/data" "$CACHE_HOST/bootstrap/" || true',
                    'sudo docker pull "$CONTAINER_IMAGE"',
                    'sudo docker run --rm '
                    '-v "$CACHE_HOST:/data" '
                    '-v "$RUN_ROOT/support:/workspace/support:ro" '
                    '-w /workspace/support '
                    '"$CONTAINER_IMAGE" '
                    'bash -lc '
                    + shlex.quote(
                        "mkdir -p /data/bootstrap && "
                        "cp -rn /workspace/support/data /data/bootstrap/ || true && "
                        f"cd /data/bootstrap && python data/cached_challenge_fineweb.py --variant {record.variant} --train-shards {record.train_shards}"
                    ),
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (bundle_root / "remote_run.sh").write_text(
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    "set -euo pipefail",
                    'RUN_ROOT="$(cd "$(dirname "$0")" && pwd)"',
                    f"CACHE_HOST={shlex.quote(self.config.cache_mount_host)}",
                    f"CONTAINER_IMAGE={shlex.quote(self.config.container_image)}",
                    'mkdir -p "$RUN_ROOT/workspace/logs"',
                    f"TELEMETRY_PATH={shlex.quote(str((Path('gpu_telemetry.csv')).as_posix()))}",
                    "(",
                    f"  while true; do nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits >> \"$RUN_ROOT/{Path('gpu_telemetry.csv').as_posix()}\"; sleep 5; done",
                    ") &",
                    "TELEM_PID=$!",
                    'cleanup() { kill "$TELEM_PID" >/dev/null 2>&1 || true; }',
                    "trap cleanup EXIT",
                    *run_env_lines,
                    "cd \"$RUN_ROOT/workspace\"",
                    "sudo docker run --rm --gpus all --ipc=host "
                    f"--shm-size={preset.shm_size} "
                    "--ulimit memlock=-1 --ulimit stack=67108864 "
                    '-u "$(id -u):$(id -g)" '
                    '-v "$CACHE_HOST:/data" '
                    '-v "$RUN_ROOT/workspace:/workspace/run" '
                    '-w /workspace/run '
                    + " ".join(f'-e {shlex.quote(key)}="${{{key}}}"' for key in ["PYTHONUNBUFFERED", "RUN_ID", "DATA_PATH", "TOKENIZER_PATH", *sorted(record.env)])
                    + ' "$CONTAINER_IMAGE" bash -lc '
                    + shlex.quote(f"mkdir -p logs && {launch_command}"),
                    "",
                ]
            ),
            encoding="utf-8",
        )
        os.chmod(bundle_root / "remote_setup.sh", 0o755)
        os.chmod(bundle_root / "remote_run.sh", 0o755)

        tar_path = self.repo_paths.bundle_dir / f"{record.run_id}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as archive:
            archive.add(bundle_root, arcname=".")
        shutil.rmtree(bundle_root)
        return tar_path

    def _upload_bundle(self, *, zone: str, instance_name: str, bundle_tar: Path, remote_root: str) -> None:
        remote_tar = f"{remote_root}.tar.gz"
        self._scp(
            zone=zone,
            instance_name=instance_name,
            source=bundle_tar,
            destination=remote_tar,
        )
        self._ssh_run(
            zone=zone,
            instance_name=instance_name,
            command=f"rm -rf {shlex.quote(remote_root)} && mkdir -p {shlex.quote(remote_root)} && tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_root)}",
        )

    def _container_repo_digest(self, *, zone: str, instance_name: str) -> str:
        completed = self._ssh(
            zone=zone,
            instance_name=instance_name,
            command=f"sudo docker image inspect {shlex.quote(self.config.container_image)} --format '{{{{index .RepoDigests 0}}}}'",
        )
        return completed.stdout.strip()

    def _host_gpu_info(self, *, zone: str, instance_name: str) -> list[str]:
        completed = self._ssh(
            zone=zone,
            instance_name=instance_name,
            command="nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
        )
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]

    def _stream_training(
        self,
        *,
        zone: str,
        instance_name: str,
        command: str,
        stdout_path: Path,
        monitor: RunMonitor | None,
    ) -> None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        target = self._instance_target(instance_name)
        process = subprocess.Popen(
            [
                "gcloud",
                "compute",
                "ssh",
                target,
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--tunnel-through-iap",
                "--command",
                command,
            ],
            cwd=self.repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        with stdout_path.open("w", encoding="utf-8") as handle:
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                append_event(stdout_path.parent / "events.jsonl", "provider.output", line.rstrip("\n"))
                if monitor is not None:
                    monitor.consume(line)
            return_code = process.wait()
        if return_code != 0:
            raise HarnessError(f"Remote training command failed with exit code {return_code}.")

    def _collect_artifacts(
        self,
        *,
        zone: str,
        instance_name: str,
        record: RunRecord,
        run_paths: RunPaths,
        remote_root: str,
        best_effort: bool = False,
    ) -> None:
        targets = [
            (f"{remote_root}/workspace/logs/{record.run_id}.txt", run_paths.train_log),
            (f"{remote_root}/gpu_telemetry.csv", run_paths.gpu_telemetry),
        ]
        for remote_path, local_path in targets:
            completed = self._scp(
                zone=zone,
                instance_name=instance_name,
                source=f"{self._instance_target(instance_name)}:{remote_path}",
                destination=local_path,
                reverse=True,
                check=not best_effort,
            )
            if completed.returncode != 0 and not best_effort:
                raise HarnessError(completed.stderr.strip() or completed.stdout.strip())

    def _delete_instance(self, *, zone: str, instance_name: str) -> None:
        run_command(
            [
                "gcloud",
                "compute",
                "instances",
                "delete",
                instance_name,
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--quiet",
            ],
            check=False,
        )

    def _ssh_run(self, *, zone: str, instance_name: str, command: str) -> None:
        completed = self._ssh(zone=zone, instance_name=instance_name, command=command, check=False)
        if completed.returncode != 0:
            raise HarnessError(completed.stderr.strip() or completed.stdout.strip())

    def _ssh(
        self,
        *,
        zone: str,
        instance_name: str,
        command: str,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        return run_command(
            [
                "gcloud",
                "compute",
                "ssh",
                self._instance_target(instance_name),
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--tunnel-through-iap",
                "--command",
                command,
            ],
            check=check,
        )

    def _scp(
        self,
        *,
        zone: str,
        instance_name: str,
        source: Path | str,
        destination: Path | str,
        reverse: bool = False,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        if reverse:
            local_destination = str(destination)
            Path(local_destination).parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                "gcloud",
                "compute",
                "scp",
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--tunnel-through-iap",
                str(source),
                local_destination,
            ]
        else:
            cmd = [
                "gcloud",
                "compute",
                "scp",
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--tunnel-through-iap",
                str(source),
                f"{self._instance_target(instance_name)}:{destination}",
            ]
        return run_command(cmd, check=check)

    def _instance_target(self, instance_name: str) -> str:
        user = os.environ.get("USER", "").strip() or self.config.ssh_user
        return f"{user}@{instance_name}"

    @staticmethod
    def _is_capacity_error(error: object) -> bool:
        text = str(error).lower()
        patterns = [
            "zone_resource_pool_exhausted",
            "does not have enough resources available",
            "could not fetch resource",
            "currently unavailable",
            "insufficient regional quota",
        ]
        return any(pattern in text for pattern in patterns)


def _dataset_dir_for_variant(name: str) -> str:
    if name.startswith("sp") and name[2:].isdigit():
        return f"fineweb10B_{name}"
    if name == "byte260":
        return "fineweb10B_byte260"
    raise HarnessError(f"Unsupported variant {name!r} for automatic dataset path resolution.")


def _tokenizer_path_for_variant(name: str, *, cache_mount: str) -> str:
    if name.startswith("sp") and name[2:].isdigit():
        vocab_size = name[2:]
        return f"{cache_mount}/bootstrap/data/tokenizers/fineweb_{vocab_size}_bpe.model"
    raise HarnessError(f"Unsupported variant {name!r} for automatic tokenizer path resolution.")
