from __future__ import annotations

import json
import subprocess
from pathlib import Path

from pgolf_harness.core import RepoPaths, write_json
from pgolf_harness.exporter import export_run
from pgolf_harness.hypotheses import create_hypothesis, load_hypothesis
from pgolf_harness.models import Profile
from pgolf_harness.runs import create_run, run_paths


def git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.name", "Test User")
    git(repo, "config", "user.email", "test@example.com")
    (repo / "README.md").write_text("# test\n", encoding="utf-8")
    (repo / "train_gpt.py").write_text("print('baseline')\n", encoding="utf-8")
    data_dir = repo / "data"
    data_dir.mkdir()
    (data_dir / "cached_challenge_fineweb.py").write_text("print('download')\n", encoding="utf-8")
    (data_dir / "tokenizer_specs.json").write_text('{"tokenizers": []}\n', encoding="utf-8")
    git(repo, "add", "README.md", "train_gpt.py", "data/cached_challenge_fineweb.py", "data/tokenizer_specs.json")
    git(repo, "commit", "-m", "initial")
    git(repo, "switch", "-c", "research")
    return repo


def test_create_hypothesis_copies_train_script_from_main(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    paths = RepoPaths(repo)
    paths.ensure_base_layout()

    created = create_hypothesis(
        repo_root=repo,
        repo_paths=paths,
        slug="alpha-hypothesis",
        title="Alpha Hypothesis",
        objective="Try one change.",
    )

    hypothesis = load_hypothesis(paths, "alpha-hypothesis")
    assert created == paths.hypothesis_dir("alpha-hypothesis")
    assert (created / "train_gpt.py").read_text(encoding="utf-8") == "print('baseline')\n"
    assert hypothesis.created_from_branch == "main"
    assert hypothesis.title == "Alpha Hypothesis"


def test_export_run_creates_records_only_submit_branch(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    paths = RepoPaths(repo)
    paths.ensure_base_layout()
    hypothesis_dir = create_hypothesis(
        repo_root=repo,
        repo_paths=paths,
        slug="exportable",
        title="Exportable Hypothesis",
        objective="Export one run.",
    )
    hypothesis = load_hypothesis(paths, "exportable")
    (hypothesis_dir / "notes.md").write_text("Strong result.\n", encoding="utf-8")

    run_record, rp = create_run(
        repo_root=repo,
        repo_paths=paths,
        hypothesis=hypothesis,
        preset="gcp:h100x1-spot",
        variant="sp1024",
        train_shards=80,
        env={},
        keep_vm=False,
        requested_zone=None,
    )
    run_record.status = "succeeded"
    write_json(rp.run_json, run_record)
    write_json(
        rp.metrics_json,
        {
            "final": {"val_loss": 1.23, "val_bpb": 1.11},
            "latest_val": {"step": 1000, "iterations": 20000},
            "submission_size_bytes": 12345678,
            "code_size_bytes": 17,
        },
    )
    write_json(
        rp.provider_json,
        {
            "provider": "gcp",
            "zone": "us-central1-c",
            "nproc_per_node": 1,
            "container_image": "runpod/parameter-golf",
        },
    )
    rp.train_log.write_text(
        "Code size: 17 bytes\n"
        "Total submission size int8+zlib: 12345678 bytes\n"
        "final_int8_zlib_roundtrip_exact val_loss:1.23000000 val_bpb:1.11000000\n",
        encoding="utf-8",
    )

    profile = Profile(author="Test User", github_id="test-user")
    result = export_run(
        repo_root=repo,
        repo_paths=paths,
        profile=profile,
        hypothesis=hypothesis,
        run=run_record,
        run_paths=rp,
        track="track_10min_16mb",
        record_name="2026-03-19_Exported",
        commit=True,
    )

    branch = result["branch"]
    files = git(repo, "ls-tree", "-r", "--name-only", branch).splitlines()
    assert f"records/track_10min_16mb/2026-03-19_Exported/README.md" in files
    assert f"records/track_10min_16mb/2026-03-19_Exported/submission.json" in files
    assert f"records/track_10min_16mb/2026-03-19_Exported/train.log" in files
    assert f"records/track_10min_16mb/2026-03-19_Exported/train_gpt.py" in files
    assert "research/profile.toml" not in files

    submission_blob = git(
        repo,
        "show",
        f"{branch}:records/track_10min_16mb/2026-03-19_Exported/submission.json",
    )
    submission = json.loads(submission_blob)
    assert submission["author"] == "Test User"
    assert submission["github_id"] == "test-user"
    assert submission["val_bpb"] == 1.11
