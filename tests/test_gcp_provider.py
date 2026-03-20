from __future__ import annotations

import tarfile
from pathlib import Path

from pgolf_harness.core import RepoPaths
from pgolf_harness.hypotheses import create_hypothesis, load_hypothesis
from pgolf_harness.models import GcpConfig
from pgolf_harness.providers.gcp import GcpProvider
from pgolf_harness.runs import create_run

from .test_repo_workflows import make_repo


def test_gcp_bundle_uses_runpod_image_and_torchrun(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    paths = RepoPaths(repo)
    paths.ensure_base_layout()
    (paths.providers_dir / "gcp.toml").write_text(
        "\n".join(
            [
                "[default]",
                'project = "buffed-by-ai"',
                'image_family = "ubuntu-accelerator-2204-amd64-with-nvidia-570"',
                'image_project = "ubuntu-os-accelerator-images"',
                'container_image = "runpod/parameter-golf"',
                "cache_disk_size_gb = 2000",
                'cache_disk_type = "pd-ssd"',
                'cache_mount_host = "/mnt/pgolf-cache"',
                'cache_mount_container = "/data"',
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
    create_hypothesis(
        repo_root=repo,
        repo_paths=paths,
        slug="bundle-test",
        title="Bundle Test",
        objective="Check remote bundle contents.",
    )
    hypothesis = load_hypothesis(paths, "bundle-test")
    run_record, rp = create_run(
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
    provider = GcpProvider(repo_root=repo, repo_paths=paths, config=GcpConfig.from_path(paths.providers_dir / "gcp.toml"))

    tar_path = provider._build_bundle(record=run_record, run_paths=rp, preset=provider.config.presets["h100x1-spot"])
    extract_dir = tmp_path / "bundle"
    extract_dir.mkdir()
    with tarfile.open(tar_path, "r:gz") as archive:
        archive.extractall(extract_dir, filter="data")

    remote_setup = (extract_dir / "remote_setup.sh").read_text(encoding="utf-8")
    remote_run = (extract_dir / "remote_run.sh").read_text(encoding="utf-8")
    assert "runpod/parameter-golf" in remote_setup
    assert "--variant sp1024 --train-shards 80" in remote_setup
    assert "torchrun --standalone --nproc_per_node=1 train_gpt.py" in remote_run
    assert "export ITERATIONS=10" in remote_run
