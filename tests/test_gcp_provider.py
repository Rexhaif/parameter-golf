from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest
from rich.console import Console

from pgolf_harness.core import HarnessError, RepoPaths, read_json
from pgolf_harness.hypotheses import create_hypothesis, load_hypothesis
from pgolf_harness.models import GcpConfig
from pgolf_harness.providers.base import RunRequest
from pgolf_harness.providers.gcp import GcpProvider
from pgolf_harness.runs import create_run

from .test_repo_workflows import make_repo


def write_gcp_config(paths: RepoPaths, *, staging_bucket: str = "pgolf-test-bucket") -> None:
    (paths.providers_dir / "gcp.toml").write_text(
        "\n".join(
            [
                "[default]",
                'project = "buffed-by-ai"',
                'image_family = "common-cu128-ubuntu-2204-nvidia-570"',
                'image_project = "deeplearning-platform-release"',
                'container_image = "runpod/parameter-golf"',
                f'staging_bucket = "{staging_bucket}"',
                'staging_prefix = "pgolf/runs"',
                "cache_disk_size_gb = 2000",
                'cache_disk_type = "pd-ssd"',
                'cache_mount_host = "/mnt/pgolf-cache"',
                'cache_mount_container = "/data"',
                "assign_external_ip = true",
                "startup_timeout_seconds = 1200",
                "ssh_timeout_seconds = 1200",
                'ssh_user = "tester"',
                "",
                "[presets.h100x1-spot]",
                'machine_type = "a3-highgpu-1g"',
                'provisioning_model = "SPOT"',
                "nproc_per_node = 1",
                'shm_size = "16g"',
                'max_run_duration = "6h"',
                'zones = ["us-central1-c"]',
                "",
            ]
        ),
        encoding="utf-8",
    )


def make_provider(tmp_path: Path, *, staging_bucket: str = "pgolf-test-bucket") -> tuple[Path, RepoPaths, GcpProvider]:
    repo = make_repo(tmp_path)
    paths = RepoPaths(repo)
    paths.ensure_base_layout()
    write_gcp_config(paths, staging_bucket=staging_bucket)
    provider = GcpProvider(repo_root=repo, repo_paths=paths, config=GcpConfig.from_path(paths.providers_dir / "gcp.toml"))
    return repo, paths, provider


def make_run(tmp_path: Path) -> tuple[GcpProvider, object, object]:
    repo, paths, provider = make_provider(tmp_path)
    create_hypothesis(
        repo_root=repo,
        repo_paths=paths,
        slug="bundle-test",
        title="Bundle Test",
        objective="Check remote bundle contents.",
    )
    hypothesis = load_hypothesis(paths, "bundle-test")
    run_record, run_paths = create_run(
        repo_root=repo,
        repo_paths=paths,
        hypothesis=hypothesis,
        preset="gcp:h100x1-spot",
        variant="sp1024",
        train_shards=80,
        env={"ITERATIONS": "10"},
        keep_vm=False,
        requested_zone=None,
    )
    return provider, run_record, run_paths


def test_gcp_bundle_contains_manifest_bootstrap_and_train_scripts(tmp_path: Path) -> None:
    provider, run_record, run_paths = make_run(tmp_path)

    tar_path = provider._build_bundle(
        record=run_record,
        run_paths=run_paths,
        preset=provider.config.presets["h100x1-spot"],
        bundle_uri="gs://pgolf-test-bucket/pgolf/runs/bundle-test/run-123/bundle.tar.gz",
    )
    extract_dir = tmp_path / "bundle"
    extract_dir.mkdir()
    with tarfile.open(tar_path, "r:gz") as archive:
        archive.extractall(extract_dir, filter="data")

    manifest = read_json(extract_dir / "run_manifest.json")
    bootstrap_script = (extract_dir / "bootstrap.sh").read_text(encoding="utf-8")
    train_script = (extract_dir / "train.sh").read_text(encoding="utf-8")

    assert manifest["container_image"] == "runpod/parameter-golf"
    assert manifest["launch_command"] == "torchrun --standalone --nproc_per_node=1 train_gpt.py"
    assert manifest["env"]["ITERATIONS"] == "10"
    assert manifest["bundle_uri"].startswith("gs://pgolf-test-bucket/")
    assert "cached_challenge_fineweb.py --variant sp1024 --train-shards 80" in bootstrap_script
    assert ".pgolf_train_shards_80" in bootstrap_script
    assert "docker pull \"$CONTAINER_IMAGE\"" not in bootstrap_script
    assert "docker run --rm --gpus all --ipc=host" in train_script
    assert "torchrun --standalone --nproc_per_node=1 train_gpt.py" in train_script
    assert "export ITERATIONS=10" in train_script
    assert 'emit_event training "status=started"' in train_script


def test_gcp_dry_run_records_startup_script_launch_plan(tmp_path: Path) -> None:
    repo, paths, provider = make_provider(tmp_path)
    create_hypothesis(
        repo_root=repo,
        repo_paths=paths,
        slug="dry-run",
        title="Dry Run",
        objective="Check provider metadata.",
    )
    hypothesis = load_hypothesis(paths, "dry-run")
    run_record, run_paths = create_run(
        repo_root=repo,
        repo_paths=paths,
        hypothesis=hypothesis,
        preset="gcp:h100x1-spot",
        variant="sp1024",
        train_shards=1,
        env={},
        keep_vm=False,
        requested_zone=None,
    )

    provider_data = provider.launch(
        RunRequest(
            hypothesis=hypothesis,
            record=run_record,
            run_paths=run_paths,
            dry_run=True,
            keep_vm=False,
            requested_zone=None,
        ),
        console=Console(record=True),
        monitor=None,
    )

    assert provider_data["launch_style"] == "startup-script"
    assert provider_data["progress_source"] == "serial-port"
    assert provider_data["boot_image_family"] == "common-cu128-ubuntu-2204-nvidia-570"
    assert provider_data["boot_image_project"] == "deeplearning-platform-release"
    assert provider_data["assign_external_ip"] is True
    assert provider_data["bundle_uri"].endswith(f"/dry-run/{run_record.run_id}/bundle.tar.gz")
    assert provider_data["completion_marker"] == f"PGOLF_EVENT phase=complete run_id={run_record.run_id}"
    assert read_json(run_paths.provider_json)["launch_style"] == "startup-script"


def test_gcp_startup_script_downloads_bundle_and_writes_clean_exit_status(tmp_path: Path) -> None:
    provider, run_record, _ = make_run(tmp_path)

    script = provider._startup_script(
        record=run_record,
        preset=provider.config.presets["h100x1-spot"],
        bundle_uri="gs://pgolf-test-bucket/pgolf/runs/bundle-test/run-123/bundle.tar.gz",
    )

    assert 'Authorization: Bearer $ACCESS_TOKEN' in script
    assert '"run_id": "${RUN_ID}"' in script
    assert '"status": "${status}"' in script
    assert 'retry_cmd 5 5 docker pull "$CONTAINER_IMAGE"' in script


def test_gcp_launch_requires_staging_bucket(tmp_path: Path) -> None:
    repo, paths, provider = make_provider(tmp_path, staging_bucket="CHANGEME_BUCKET")
    create_hypothesis(
        repo_root=repo,
        repo_paths=paths,
        slug="missing-bucket",
        title="Missing Bucket",
        objective="Require a configured staging bucket.",
    )
    hypothesis = load_hypothesis(paths, "missing-bucket")
    run_record, run_paths = create_run(
        repo_root=repo,
        repo_paths=paths,
        hypothesis=hypothesis,
        preset="gcp:h100x1-spot",
        variant="sp1024",
        train_shards=1,
        env={},
        keep_vm=False,
        requested_zone=None,
    )

    with pytest.raises(HarnessError, match="staging_bucket"):
        provider.launch(
            RunRequest(
                hypothesis=hypothesis,
                record=run_record,
                run_paths=run_paths,
                dry_run=True,
                keep_vm=False,
                requested_zone=None,
            ),
            console=Console(record=True),
            monitor=None,
        )


def test_gcp_provider_event_parser_understands_completion_marker(tmp_path: Path) -> None:
    _, _, provider = make_provider(tmp_path)

    event = provider._parse_provider_event("PGOLF_EVENT phase=complete run_id=abc123 status=succeeded exit_code=0")

    assert event == {
        "phase": "complete",
        "run_id": "abc123",
        "status": "succeeded",
        "exit_code": "0",
    }


def test_gcp_provider_event_parser_understands_startup_script_prefixed_marker(tmp_path: Path) -> None:
    _, _, provider = make_provider(tmp_path)

    event = provider._parse_provider_event(
        "[  387.675757] google_metadata_script_runner[1489]: startup-script: PGOLF_EVENT "
        "phase=complete run_id=abc123 status=succeeded exit_code=0"
    )

    assert event == {
        "phase": "complete",
        "run_id": "abc123",
        "status": "succeeded",
        "exit_code": "0",
    }
