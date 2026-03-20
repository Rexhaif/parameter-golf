from __future__ import annotations

import json
from pathlib import Path

from .core import HarnessError, MAIN_BRANCH, RepoPaths, git, git_commit, iso_now, read_json
from .git_ops import temporary_submit_worktree
from .models import HypothesisConfig, Profile, RunPaths, RunRecord


def infer_blurb(hypothesis: HypothesisConfig, metrics: dict[str, object]) -> str:
    final = metrics.get("final", {})
    val_bpb = final.get("val_bpb")
    return (
        f"{hypothesis.title} from hypothesis {hypothesis.slug}, exported from the research harness. "
        f"Final val_bpb: {val_bpb}."
    )


def render_readme(
    *,
    hypothesis: HypothesisConfig,
    run: RunRecord,
    metrics: dict[str, object],
    provider: dict[str, object],
    notes_text: str,
) -> str:
    final = metrics.get("final", {})
    latest_val = metrics.get("latest_val") or {}
    launch_command = run.launch_command.format(nproc_per_node=provider.get("nproc_per_node", "N"))
    notes = notes_text.strip() or "Add hypothesis rationale, ablations, and caveats here."
    lines = [
        f"# {hypothesis.title}",
        "",
        f"Exported from hypothesis `{run.hypothesis_slug}` run `{run.run_id}`.",
        "",
        "## Summary",
        f"- Final `val_loss`: `{final.get('val_loss', 'n/a')}`",
        f"- Final `val_bpb`: `{final.get('val_bpb', 'n/a')}`",
        f"- Last validation step: `{latest_val.get('step', 'n/a')}` / `{latest_val.get('iterations', 'n/a')}`",
        f"- Provider preset: `{run.preset}`",
        f"- Selected zone: `{provider.get('zone', 'n/a')}`",
        f"- Runtime image: `{provider.get('container_image', 'n/a')}`",
        "",
        "## Launch Command",
        "```bash",
        launch_command,
        "```",
        "",
        "## Notes",
        notes,
        "",
        "## Included Files",
        "- `train_gpt.py`",
        "- `train.log`",
        "- `submission.json`",
        "",
    ]
    return "\n".join(lines)


def export_run(
    *,
    repo_root: Path,
    repo_paths: RepoPaths,
    profile: Profile,
    hypothesis: HypothesisConfig,
    run: RunRecord,
    run_paths: RunPaths,
    track: str,
    record_name: str,
    commit: bool,
) -> dict[str, object]:
    if run.status != "succeeded":
        raise HarnessError(f"Only succeeded runs can be exported, got status={run.status!r}.")
    if not run_paths.train_log.exists():
        raise HarnessError(f"Missing canonical train log at {run_paths.train_log}")
    metrics = read_json(run_paths.metrics_json)
    provider = read_json(run_paths.provider_json)
    final = metrics.get("final", {})
    if "val_bpb" not in final or "val_loss" not in final:
        raise HarnessError("Run metrics are missing final_int8_zlib_roundtrip_exact values.")
    if "submission_size_bytes" not in metrics or "code_size_bytes" not in metrics:
        raise HarnessError("Run metrics are missing submission size information.")

    relative_record_dir = Path("records") / track / record_name
    desired_branch = f"submit/{track}/{record_name}-{run.run_id}"
    notes_text = (repo_paths.hypothesis_dir(hypothesis.slug) / "notes.md").read_text(encoding="utf-8")

    with temporary_submit_worktree(
        repo_root,
        repo_paths,
        base_branch=MAIN_BRANCH,
        desired_branch=desired_branch,
    ) as (branch_name, worktree_path):
        record_dir = worktree_path / relative_record_dir
        record_dir.mkdir(parents=True, exist_ok=False)
        (record_dir / "train_gpt.py").write_text(run_paths.code_path.read_text(encoding="utf-8"), encoding="utf-8")
        (record_dir / "train.log").write_text(run_paths.train_log.read_text(encoding="utf-8"), encoding="utf-8")
        submission = {
            "author": profile.author,
            "github_id": profile.github_id,
            "name": hypothesis.title,
            "blurb": infer_blurb(hypothesis, metrics),
            "date": iso_now(),
            "val_loss": final["val_loss"],
            "val_bpb": final["val_bpb"],
            "bytes_total": metrics["submission_size_bytes"],
            "bytes_code": metrics["code_size_bytes"],
        }
        (record_dir / "submission.json").write_text(json.dumps(submission, indent=2) + "\n", encoding="utf-8")
        readme = render_readme(
            hypothesis=hypothesis,
            run=run,
            metrics=metrics,
            provider=provider,
            notes_text=notes_text,
        )
        (record_dir / "README.md").write_text(readme, encoding="utf-8")

        status = (
            subprocess_status(repo_root=worktree_path, relative_record_dir=relative_record_dir)
            if commit
            else []
        )
        if commit:
            if not status or any(not item.startswith(str(relative_record_dir)) for item in status):
                raise HarnessError("Export worktree diff is not records-only.")
            git(worktree_path, "add", "--", str(relative_record_dir))
            git_commit(worktree_path, "-m", f"records: add {record_name} from {run.hypothesis_slug}/{run.run_id}")
            commit_id = git(worktree_path, "rev-parse", "HEAD").stdout.strip()
        else:
            commit_id = None
        return {
            "branch": branch_name,
            "worktree": str(worktree_path),
            "record_dir": str(relative_record_dir),
            "commit": commit_id,
        }


def subprocess_status(*, repo_root: Path, relative_record_dir: Path) -> list[str]:
    from .core import git

    status = git(repo_root, "status", "--porcelain", "--untracked-files=all", "--", str(relative_record_dir)).stdout
    paths: list[str] = []
    for line in status.splitlines():
        if not line:
            continue
        paths.append(line[3:])
    return paths
