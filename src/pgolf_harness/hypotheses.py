from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .core import MAIN_BRANCH, RESEARCH_BRANCH, HarnessError, RepoPaths, compact_timestamp, current_branch, head_commit, iso_now, read_file_from_branch, slugify
from .models import HypothesisConfig


@dataclass
class HypothesisSummary:
    slug: str
    title: str
    created_at: str
    latest_run_id: str | None
    latest_status: str | None
    latest_val_bpb: float | None


def hypothesis_config_path(paths: RepoPaths, slug: str) -> Path:
    return paths.hypothesis_dir(slug) / "hypothesis.toml"


def load_hypothesis(paths: RepoPaths, slug: str) -> HypothesisConfig:
    path = hypothesis_config_path(paths, slug)
    if not path.exists():
        raise HarnessError(f"Hypothesis {slug!r} does not exist.")
    return HypothesisConfig.from_path(path)


def create_hypothesis(
    *,
    repo_root: Path,
    repo_paths: RepoPaths,
    slug: str,
    title: str,
    objective: str,
    main_branch: str = MAIN_BRANCH,
) -> Path:
    if current_branch(repo_root) != RESEARCH_BRANCH:
        raise HarnessError("Create hypotheses from the research branch only.")
    slug = slugify(slug)
    hypothesis_dir = repo_paths.hypothesis_dir(slug)
    if hypothesis_dir.exists():
        raise HarnessError(f"Hypothesis {slug!r} already exists.")
    hypothesis_dir.mkdir(parents=True, exist_ok=False)
    (hypothesis_dir / "runs").mkdir(parents=True, exist_ok=True)
    train_script = read_file_from_branch(repo_root, main_branch, "train_gpt.py")
    (hypothesis_dir / "train_gpt.py").write_text(train_script, encoding="utf-8")
    config = HypothesisConfig(
        slug=slug,
        title=title,
        objective=objective,
        created_at=iso_now(),
        created_from_branch=main_branch,
        created_from_commit=head_commit(repo_root, main_branch),
    )
    (hypothesis_dir / "hypothesis.toml").write_text(config.to_toml(), encoding="utf-8")
    notes = "\n".join(
        [
            f"# {title}",
            "",
            f"- Slug: `{slug}`",
            f"- Created: `{compact_timestamp()}`",
            "",
            "## Objective",
            objective or "Fill in the working hypothesis and success criteria.",
            "",
            "## Notes",
            "- Keep rationale, surprises, and export-worthy observations here.",
            "",
        ]
    )
    (hypothesis_dir / "notes.md").write_text(notes, encoding="utf-8")
    return hypothesis_dir


def list_hypotheses(repo_paths: RepoPaths) -> list[HypothesisSummary]:
    from .runs import load_metrics_if_present, latest_run_record

    summaries: list[HypothesisSummary] = []
    for candidate in sorted(repo_paths.hypotheses_dir.iterdir()):
        if not candidate.is_dir():
            continue
        config_path = candidate / "hypothesis.toml"
        if not config_path.exists():
            continue
        config = HypothesisConfig.from_path(config_path)
        run_record = latest_run_record(repo_paths, config.slug)
        metrics = (
            load_metrics_if_present(repo_paths.run_dir(config.slug, run_record.run_id) / "metrics.json")
            if run_record is not None
            else None
        )
        summaries.append(
            HypothesisSummary(
                slug=config.slug,
                title=config.title,
                created_at=config.created_at,
                latest_run_id=run_record.run_id if run_record is not None else None,
                latest_status=run_record.status if run_record is not None else None,
                latest_val_bpb=(metrics or {}).get("final", {}).get("val_bpb"),
            )
        )
    return summaries
