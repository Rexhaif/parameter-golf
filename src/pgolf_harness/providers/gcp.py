from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

from rich.console import Console

from ..core import HarnessError, MAIN_BRANCH, RepoPaths, iso_now, read_file_from_branch, run_command, write_json
from ..models import GcpConfig, GcpPreset, RunPaths, RunRecord
from ..runs import append_event, finalize_metrics, save_run_record
from ..ui import RunMonitor
from .base import Provider, RunRequest


SERIAL_POLL_SECONDS = 5


class CapacityError(HarnessError):
    """Raised when a zone has no capacity and the provider should fall back."""


class GcpProvider(Provider):
    name = "gcp"

    def __init__(self, *, repo_root: Path, repo_paths: RepoPaths, config: GcpConfig) -> None:
        self.repo_root = repo_root
        self.repo_paths = repo_paths
        self.config = config

    def launch(self, request: RunRequest, *, console: Console, monitor: RunMonitor | None) -> dict[str, object]:
        self._validate_config()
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
        del console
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
        artifacts_collected = False
        bundle_tar: Path | None = None
        completion: dict[str, str] | None = None
        remote_root = self._remote_root(record.run_id)
        try:
            bundle_uri = str(provider_data["bundle_uri"])
            bundle_tar = self._build_bundle(record=record, run_paths=run_paths, preset=preset, bundle_uri=bundle_uri)

            if monitor is not None:
                monitor.set_status("Uploading bundle", Path(bundle_uri).name)
            upload_data = self._upload_bundle(bundle_tar=bundle_tar, bundle_uri=bundle_uri)
            provider_data.update(upload_data)
            write_json(run_paths.provider_json, provider_data)
            append_event(
                run_paths.events_jsonl,
                "provider.bundle_uploaded",
                "Uploaded run bundle to Cloud Storage.",
                bundle_uri=bundle_uri,
                generation=upload_data.get("bundle_generation"),
            )

            if monitor is not None:
                monitor.set_status("Ensuring cache disk", f"{zone} / {disk_name}")
            self._ensure_cache_disk(zone=zone, disk_name=disk_name)

            if monitor is not None:
                monitor.set_status("Creating VM", f"{zone} / {instance_name}")
            self._create_instance(
                zone=zone,
                instance_name=instance_name,
                disk_name=disk_name,
                preset=preset,
                record=record,
                bundle_uri=bundle_uri,
            )
            created_instance = True

            if monitor is not None:
                monitor.set_status("Monitoring serial output", f"{zone} / {instance_name}")
            completion = self._wait_for_completion(
                zone=zone,
                instance_name=instance_name,
                run_paths=run_paths,
                timeout_seconds=self._monitor_timeout_seconds(preset),
                monitor=monitor,
            )
            provider_data["completion"] = completion
            write_json(run_paths.provider_json, provider_data)

            if monitor is not None:
                monitor.set_status("Collecting artifacts", "train.log and telemetry")
            self._collect_artifacts(
                zone=zone,
                instance_name=instance_name,
                record=record,
                run_paths=run_paths,
                remote_root=remote_root,
            )
            artifacts_collected = True

            exit_status = self._read_exit_status(run_paths.exit_status_json)
            provider_data["exit_status"] = exit_status
            provider_data["container_repo_digest"] = self._best_effort_container_repo_digest(
                zone=zone,
                instance_name=instance_name,
                run_paths=run_paths,
            )
            provider_data["host_gpus"] = self._best_effort_host_gpu_info(
                zone=zone,
                instance_name=instance_name,
                run_paths=run_paths,
            )

            if exit_status.get("status") != "succeeded":
                raise HarnessError(self._failure_message(exit_status))
            if completion.get("status") != "succeeded":
                raise HarnessError(self._failure_message(completion))
            if not run_paths.train_log.exists():
                raise HarnessError("Remote training completed without a train.log artifact.")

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
            if completion is not None:
                provider_data["completion"] = completion
            try:
                if created_instance and not artifacts_collected:
                    self._collect_artifacts(
                        zone=zone,
                        instance_name=instance_name,
                        record=record,
                        run_paths=run_paths,
                        remote_root=remote_root,
                        best_effort=True,
                    )
                if run_paths.exit_status_json.exists():
                    provider_data["exit_status"] = self._read_exit_status(run_paths.exit_status_json)
                if run_paths.train_log.exists():
                    finalize_metrics(run_paths, run_paths.train_log.read_text(encoding="utf-8"))
                write_json(run_paths.provider_json, provider_data)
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

    def _validate_config(self) -> None:
        bucket = self._normalized_staging_bucket()
        if not bucket or bucket.upper().startswith("CHANGEME"):
            raise HarnessError("GCP staging_bucket is not configured. Set research/providers/gcp.toml [default].staging_bucket.")

    def _normalized_staging_bucket(self) -> str:
        bucket = self.config.staging_bucket.strip()
        if bucket.startswith("gs://"):
            bucket = bucket[5:]
        bucket = bucket.strip("/")
        if "/" in bucket:
            raise HarnessError(
                "GCP staging_bucket must be a bucket name only. Put any object path component into staging_prefix."
            )
        return bucket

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
            "launch_style": "startup-script",
            "boot_image_family": self.config.image_family,
            "boot_image_project": self.config.image_project,
            "bundle_uri": self._bundle_uri(record),
            "bundle_generation": None,
            "progress_source": "serial-port",
            "completion_marker": self._completion_marker(record.run_id),
            "assign_external_ip": self.config.assign_external_ip,
            "staging_bucket": self._normalized_staging_bucket(),
            "staging_prefix": self.config.staging_prefix,
        }

    def _instance_name(self, record: RunRecord) -> str:
        stem = f"pgolf-{record.hypothesis_slug[:16]}-{record.run_id}".lower()
        cleaned = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in stem)
        return cleaned[:63].strip("-")

    def _disk_name(self, variant: str, zone: str) -> str:
        base = f"pgolf-cache-{variant}-{zone}"
        cleaned = "".join(ch if ch.isalnum() or ch == "-" else "-" for ch in base.lower())
        return cleaned[:63].strip("-")

    def _bundle_uri(self, record: RunRecord) -> str:
        parts = [self.config.staging_prefix.strip("/"), record.hypothesis_slug, record.run_id, "bundle.tar.gz"]
        object_path = "/".join(part for part in parts if part)
        return f"gs://{self._normalized_staging_bucket()}/{object_path}"

    def _completion_marker(self, run_id: str) -> str:
        return f"PGOLF_EVENT phase=complete run_id={run_id}"

    def _bundle_download_url(self, bundle_uri: str) -> str:
        bucket, object_path = _split_gcs_uri(bundle_uri)
        return f"https://storage.googleapis.com/download/storage/v1/b/{quote(bucket, safe='')}/o/{quote(object_path, safe='')}?alt=media"

    def _startup_script(self, *, record: RunRecord, preset: GcpPreset, bundle_uri: str) -> str:
        run_root = self._remote_root(record.run_id)
        bundle_download_url = self._bundle_download_url(bundle_uri)
        lines = [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"RUN_ID={shlex.quote(record.run_id)}",
            f"RUN_ROOT={shlex.quote(run_root)}",
            "STARTUP_LOG=/var/log/pgolf-startup.log",
            f"BUNDLE_URI={shlex.quote(bundle_uri)}",
            f"BUNDLE_DOWNLOAD_URL={shlex.quote(bundle_download_url)}",
            'BUNDLE_TAR="$RUN_ROOT/bundle.tar.gz"',
            f"CACHE_HOST={shlex.quote(self.config.cache_mount_host)}",
            f"CONTAINER_IMAGE={shlex.quote(self.config.container_image)}",
            "DEVICE=/dev/disk/by-id/google-pgolf-cache",
            'mkdir -p "$RUN_ROOT"',
            'chmod 0777 "$RUN_ROOT"',
            'if [ -e /dev/ttyS0 ]; then',
            '  exec > >(tee -a "$STARTUP_LOG" /dev/ttyS0) 2>&1',
            "else",
            '  exec > >(tee -a "$STARTUP_LOG") 2>&1',
            "fi",
            "emit_event() {",
            '  local phase="$1"',
            "  shift",
            '  echo "PGOLF_EVENT phase=${phase} run_id=${RUN_ID} $*"',
            "}",
            "retry_cmd() {",
            '  local attempts="$1"',
            '  local sleep_seconds="$2"',
            "  shift 2",
            "  local try=1",
            '  until "$@"; do',
            '    if [ "$try" -ge "$attempts" ]; then',
            "      return 1",
            "    fi",
            '    try=$((try + 1))',
            '    sleep "$sleep_seconds"',
            "  done",
            "}",
            "write_exit_status() {",
            '  local status="$1"',
            '  local exit_code="$2"',
            "  local finished_at",
            '  finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"',
            '  cat > "$RUN_ROOT/exit_status.json" <<EOF',
            "{",
            '  "run_id": "${RUN_ID}",',
            '  "status": "${status}",',
            '  "exit_code": ${exit_code},',
            '  "finished_at": "${finished_at}"',
            "}",
            "EOF",
            '  chmod a+r "$RUN_ROOT/exit_status.json" || true',
            "}",
            "on_exit() {",
            '  local exit_code="$?"',
            "  set +e",
            '  local status="failed"',
            '  if [ "$exit_code" -eq 0 ]; then',
            '    status="succeeded"',
            "  fi",
            '  write_exit_status "$status" "$exit_code"',
            '  chmod -R a+rX "$RUN_ROOT" || true',
            '  emit_event complete "status=${status}" "exit_code=${exit_code}"',
            '  exit "$exit_code"',
            "}",
            "trap on_exit EXIT",
            'emit_event boot "status=starting"',
            'if ! command -v curl >/dev/null 2>&1; then',
            '  emit_event boot "status=installing-curl"',
            '  export DEBIAN_FRONTEND=noninteractive',
            "  apt-get update",
            "  apt-get install -y ca-certificates curl",
            "fi",
            'if ! command -v docker >/dev/null 2>&1; then',
            '  emit_event boot "status=installing-docker"',
            '  export DEBIAN_FRONTEND=noninteractive',
            "  apt-get update",
            "  apt-get install -y docker.io",
            "fi",
            'systemctl enable --now docker',
            "for _ in $(seq 1 60); do",
            '  if docker info >/dev/null 2>&1; then',
            "    break",
            "  fi",
            "  sleep 2",
            "done",
            "docker info >/dev/null 2>&1",
            "for _ in $(seq 1 60); do",
            '  if nvidia-smi >/dev/null 2>&1; then',
            "    break",
            "  fi",
            "  sleep 2",
            "done",
            "nvidia-smi >/dev/null 2>&1",
            'emit_event cache "status=waiting" "device=${DEVICE}"',
            "for _ in $(seq 1 60); do",
            '  if [ -e "$DEVICE" ]; then',
            "    break",
            "  fi",
            "  sleep 2",
            "done",
            '[ -e "$DEVICE" ]',
            'mkdir -p "$CACHE_HOST"',
            'if ! blkid "$DEVICE" >/dev/null 2>&1; then',
            '  mkfs.ext4 -F "$DEVICE"',
            "fi",
            'if ! mountpoint -q "$CACHE_HOST"; then',
            '  mount -o discard,defaults "$DEVICE" "$CACHE_HOST"',
            "fi",
            'chmod 0777 "$CACHE_HOST"',
            'emit_event cache "status=mounted" "path=${CACHE_HOST}"',
            'emit_event bundle "status=downloading" "uri=${BUNDLE_URI}"',
            "ACCESS_TOKEN=\"$(curl -fsS -H 'Metadata-Flavor: Google' "
            "'http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token' "
            "| sed -n 's/.*\"access_token\"[[:space:]]*:[[:space:]]*\"\\([^\"]*\\)\".*/\\1/p')\"",
            '[ -n "$ACCESS_TOKEN" ]',
            'curl -fL --retry 5 --retry-all-errors --retry-delay 2 '
            '-H "Authorization: Bearer $ACCESS_TOKEN" "$BUNDLE_DOWNLOAD_URL" -o "$BUNDLE_TAR"',
            'tar -xzf "$BUNDLE_TAR" -C "$RUN_ROOT"',
            'chmod 0755 "$RUN_ROOT/bootstrap.sh" "$RUN_ROOT/train.sh"',
            'emit_event bundle "status=ready" "root=${RUN_ROOT}"',
            'emit_event container "status=pulling" "image=${CONTAINER_IMAGE}"',
            'retry_cmd 5 5 docker pull "$CONTAINER_IMAGE"',
            'emit_event container "status=ready" "image=${CONTAINER_IMAGE}"',
            'bash "$RUN_ROOT/bootstrap.sh"',
            'bash "$RUN_ROOT/train.sh"',
        ]
        return "\n".join(lines) + "\n"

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

    def _create_instance(
        self,
        *,
        zone: str,
        instance_name: str,
        disk_name: str,
        preset: GcpPreset,
        record: RunRecord,
        bundle_uri: str,
    ) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(self._startup_script(record=record, preset=preset, bundle_uri=bundle_uri))
            startup_path = Path(handle.name)
        try:
            cmd = [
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
                "--disk",
                f"name={disk_name},device-name=pgolf-cache,mode=rw,boot=no,auto-delete=no",
                "--metadata-from-file",
                f"startup-script={startup_path}",
            ]
            if not self.config.assign_external_ip:
                cmd.append("--no-address")
            completed = run_command(cmd, check=False)
        finally:
            startup_path.unlink(missing_ok=True)
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "instance create failed"
            if self._is_capacity_error(message):
                raise CapacityError(message)
            raise HarnessError(message)

    def _build_bundle(self, *, record: RunRecord, run_paths: RunPaths, preset: GcpPreset, bundle_uri: str) -> Path:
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
        runtime_env = {
            "PYTHONUNBUFFERED": "1",
            "RUN_ID": record.run_id,
            "DATA_PATH": f"{self.config.cache_mount_container}/bootstrap/data/datasets/{dataset_dir}",
            "TOKENIZER_PATH": tokenizer_path,
            **record.env,
        }
        launch_command = record.launch_command.format(nproc_per_node=preset.nproc_per_node)
        manifest = {
            "run_id": record.run_id,
            "hypothesis_slug": record.hypothesis_slug,
            "preset": record.preset,
            "variant": record.variant,
            "train_shards": record.train_shards,
            "bundle_uri": bundle_uri,
            "container_image": self.config.container_image,
            "cache_mount_host": self.config.cache_mount_host,
            "cache_mount_container": self.config.cache_mount_container,
            "dataset_dir": dataset_dir,
            "tokenizer_path": tokenizer_path,
            "nproc_per_node": preset.nproc_per_node,
            "shm_size": preset.shm_size,
            "launch_command": launch_command,
            "completion_marker": self._completion_marker(record.run_id),
            "code_sha256": record.code_sha256,
            "git_commit": record.git_commit,
            "main_commit": record.main_commit,
            "env": runtime_env,
        }
        write_json(bundle_root / "run_manifest.json", manifest)

        marker_path = f"{self.config.cache_mount_host}/bootstrap/data/datasets/{dataset_dir}/.pgolf_train_shards_{record.train_shards}"
        bootstrap_script = "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'RUN_ROOT="$(cd "$(dirname "$0")" && pwd)"',
                f"RUN_ID={shlex.quote(record.run_id)}",
                f"CACHE_HOST={shlex.quote(self.config.cache_mount_host)}",
                f"CONTAINER_IMAGE={shlex.quote(self.config.container_image)}",
                f"VARIANT={shlex.quote(record.variant)}",
                f"TRAIN_SHARDS={record.train_shards}",
                f"MARKER_PATH={shlex.quote(marker_path)}",
                "emit_event() {",
                '  local phase="$1"',
                "  shift",
                '  echo "PGOLF_EVENT phase=${phase} run_id=${RUN_ID} $*"',
                "}",
                'emit_event dataset "status=preparing" "variant=${VARIANT}" "train_shards=${TRAIN_SHARDS}"',
                'mkdir -p "$CACHE_HOST/bootstrap"',
                'cp -rn "$RUN_ROOT/support/data" "$CACHE_HOST/bootstrap/" || true',
                'if [ -f "$MARKER_PATH" ]; then',
                '  emit_event dataset "status=cache-hit" "variant=${VARIANT}" "train_shards=${TRAIN_SHARDS}"',
                "  exit 0",
                "fi",
                'emit_event dataset "status=bootstrap" "variant=${VARIANT}" "train_shards=${TRAIN_SHARDS}"',
                'docker run --rm '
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
                'mkdir -p "$(dirname "$MARKER_PATH")"',
                'touch "$MARKER_PATH"',
                'emit_event dataset "status=ready" "variant=${VARIANT}" "train_shards=${TRAIN_SHARDS}"',
            ]
        )
        (bundle_root / "bootstrap.sh").write_text(bootstrap_script + "\n", encoding="utf-8")

        env_keys = ["PYTHONUNBUFFERED", "RUN_ID", "DATA_PATH", "TOKENIZER_PATH", *sorted(record.env)]
        export_lines = [f"export {key}={shlex.quote(runtime_env[key])}" for key in env_keys]
        docker_env_flags = " ".join(f"-e {shlex.quote(key)}" for key in env_keys)
        train_script = "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'RUN_ROOT="$(cd "$(dirname "$0")" && pwd)"',
                f"RUN_ID={shlex.quote(record.run_id)}",
                f"CACHE_HOST={shlex.quote(self.config.cache_mount_host)}",
                f"CONTAINER_IMAGE={shlex.quote(self.config.container_image)}",
                f"TRAIN_LOG={shlex.quote(f'{self._remote_root(record.run_id)}/workspace/logs/{record.run_id}.txt')}",
                f"GPU_TELEMETRY={shlex.quote(f'{self._remote_root(record.run_id)}/gpu_telemetry.csv')}",
                "emit_event() {",
                '  local phase="$1"',
                "  shift",
                '  echo "PGOLF_EVENT phase=${phase} run_id=${RUN_ID} $*"',
                "}",
                'mkdir -p "$RUN_ROOT/workspace/logs"',
                'touch "$GPU_TELEMETRY"',
                "(",
                '  while true; do',
                '    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits >> "$GPU_TELEMETRY" 2>/dev/null || true',
                "    sleep 5",
                "  done",
                ") &",
                "TELEM_PID=$!",
                'cleanup() { kill "$TELEM_PID" >/dev/null 2>&1 || true; }',
                "trap cleanup EXIT",
                *export_lines,
                'emit_event training "status=started" "nproc_per_node=' + str(preset.nproc_per_node) + '"',
                'cd "$RUN_ROOT/workspace"',
                "docker run --rm --gpus all --ipc=host "
                f"--shm-size={preset.shm_size} "
                "--ulimit memlock=-1 --ulimit stack=67108864 "
                '-v "$CACHE_HOST:/data" '
                '-v "$RUN_ROOT/workspace:/workspace/run" '
                '-w /workspace/run '
                f"{docker_env_flags} "
                '"$CONTAINER_IMAGE" bash -lc '
                + shlex.quote(f"mkdir -p logs && {launch_command}")
                + ' 2>&1 | tee "$TRAIN_LOG"',
                'emit_event training "status=finished" "log_name=' + record.run_id + '.txt"',
            ]
        )
        (bundle_root / "train.sh").write_text(train_script + "\n", encoding="utf-8")
        os.chmod(bundle_root / "bootstrap.sh", 0o755)
        os.chmod(bundle_root / "train.sh", 0o755)

        tar_path = self.repo_paths.bundle_dir / f"{record.run_id}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as archive:
            archive.add(bundle_root, arcname=".")
        shutil.rmtree(bundle_root)
        return tar_path

    def _upload_bundle(self, *, bundle_tar: Path, bundle_uri: str) -> dict[str, object]:
        run_command(["gcloud", "storage", "cp", str(bundle_tar), bundle_uri])
        metadata = json.loads(
            run_command(["gcloud", "storage", "objects", "describe", bundle_uri, "--format=json"]).stdout
        )
        return {
            "bundle_uri": bundle_uri,
            "bundle_generation": metadata.get("generation"),
            "bundle_size_bytes": int(metadata.get("size", 0)),
        }

    def _wait_for_completion(
        self,
        *,
        zone: str,
        instance_name: str,
        run_paths: RunPaths,
        timeout_seconds: int,
        monitor: RunMonitor | None,
    ) -> dict[str, str]:
        deadline = time.time() + timeout_seconds
        offset = 0
        stdout_path = run_paths.stdout_log
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        while time.time() < deadline:
            completed = run_command(
                [
                    "gcloud",
                    "compute",
                    "instances",
                    "get-serial-port-output",
                    instance_name,
                    "--project",
                    self.config.project,
                    "--zone",
                    zone,
                    "--start",
                    str(offset),
                ],
                check=False,
            )
            if completed.returncode == 0 and completed.stdout:
                chunk = completed.stdout
                offset += len(chunk.encode("utf-8"))
                with stdout_path.open("a", encoding="utf-8") as handle:
                    handle.write(chunk)
                completion = self._consume_serial_chunk(chunk=chunk, run_paths=run_paths, monitor=monitor)
                if completion is not None:
                    return completion
            status = self._instance_status(zone=zone, instance_name=instance_name)
            if status in {"STOPPING", "TERMINATED", "SUSPENDED", "NOT_FOUND"}:
                raise HarnessError(f"Instance {instance_name} entered {status} before emitting a completion marker.")
            time.sleep(SERIAL_POLL_SECONDS)
        raise HarnessError(f"Timed out waiting for completion marker from VM {instance_name} in {zone}.")

    def _consume_serial_chunk(
        self,
        *,
        chunk: str,
        run_paths: RunPaths,
        monitor: RunMonitor | None,
    ) -> dict[str, str] | None:
        completion: dict[str, str] | None = None
        for raw_line in chunk.splitlines():
            line = raw_line.rstrip("\n")
            if not line:
                continue
            append_event(run_paths.events_jsonl, "provider.output", line)
            if monitor is not None:
                monitor.consume(line)
            event = self._parse_provider_event(line)
            if event is None:
                continue
            append_event(run_paths.events_jsonl, "provider.phase", "Provider phase update.", event=event)
            if monitor is not None:
                monitor.set_status(*self._monitor_status_from_event(event))
            if event.get("phase") == "complete":
                completion = event
        return completion

    def _monitor_status_from_event(self, event: dict[str, str]) -> tuple[str, str]:
        phase = event.get("phase", "provider")
        status = event.get("status", "unknown")
        phase_titles = {
            "boot": "Booting VM",
            "cache": "Preparing cache",
            "bundle": "Preparing bundle",
            "container": "Preparing runtime",
            "dataset": "Dataset bootstrap",
            "training": "Training",
            "complete": "Run complete",
        }
        title = phase_titles.get(phase, "Provider progress")
        details = " ".join(
            f"{key}={value}"
            for key, value in event.items()
            if key not in {"phase", "run_id"} and value != ""
        )
        return title, details or status

    def _parse_provider_event(self, line: str) -> dict[str, str] | None:
        marker = "PGOLF_EVENT "
        marker_index = line.find(marker)
        if marker_index < 0:
            return None
        payload = line[marker_index:]
        event: dict[str, str] = {}
        for token in payload.split()[1:]:
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            event[key] = value
        return event or None

    def _instance_status(self, *, zone: str, instance_name: str) -> str:
        completed = run_command(
            [
                "gcloud",
                "compute",
                "instances",
                "describe",
                instance_name,
                "--project",
                self.config.project,
                "--zone",
                zone,
                "--format=get(status)",
            ],
            check=False,
        )
        if completed.returncode != 0:
            return "NOT_FOUND"
        return completed.stdout.strip() or "UNKNOWN"

    def _monitor_timeout_seconds(self, preset: GcpPreset) -> int:
        return self.config.startup_timeout_seconds + _duration_to_seconds(preset.max_run_duration) + 600

    def _remote_root(self, run_id: str) -> str:
        return f"/var/lib/pgolf/{run_id}"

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
            (f"{remote_root}/exit_status.json", run_paths.exit_status_json),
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

    def _read_exit_status(self, path: Path) -> dict[str, object]:
        return json.loads(path.read_text(encoding="utf-8"))

    def _failure_message(self, payload: dict[str, object]) -> str:
        status = payload.get("status", "failed")
        exit_code = payload.get("exit_code", "unknown")
        return f"Remote run reported status={status!r} exit_code={exit_code!r}."

    def _best_effort_container_repo_digest(self, *, zone: str, instance_name: str, run_paths: RunPaths) -> str | None:
        try:
            completed = self._ssh(
                zone=zone,
                instance_name=instance_name,
                command=f"sudo docker image inspect {shlex.quote(self.config.container_image)} --format '{{{{index .RepoDigests 0}}}}'",
            )
        except Exception as exc:
            append_event(run_paths.events_jsonl, "provider.metadata_failed", str(exc), field="container_repo_digest")
            return None
        value = completed.stdout.strip()
        return value or None

    def _best_effort_host_gpu_info(self, *, zone: str, instance_name: str, run_paths: RunPaths) -> list[str]:
        try:
            completed = self._ssh(
                zone=zone,
                instance_name=instance_name,
                command="nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
            )
        except Exception as exc:
            append_event(run_paths.events_jsonl, "provider.metadata_failed", str(exc), field="host_gpus")
            return []
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]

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


def _split_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise HarnessError(f"Expected a gs:// URI, got {uri!r}.")
    bucket, _, object_path = uri[5:].partition("/")
    if not bucket or not object_path:
        raise HarnessError(f"Expected a gs://bucket/object URI, got {uri!r}.")
    return bucket, object_path


def _duration_to_seconds(value: str) -> int:
    text = value.strip().lower()
    if not text:
        raise HarnessError("Expected a non-empty duration string.")
    if text.isdigit():
        return int(text)
    unit = text[-1]
    amount_text = text[:-1]
    if not amount_text.isdigit():
        raise HarnessError(f"Unsupported duration {value!r}.")
    amount = int(amount_text)
    if unit == "s":
        return amount
    if unit == "m":
        return amount * 60
    if unit == "h":
        return amount * 3600
    if unit == "d":
        return amount * 86400
    raise HarnessError(f"Unsupported duration {value!r}.")
