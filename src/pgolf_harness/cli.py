from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .core import DEFAULT_TRAIN_SHARDS, DEFAULT_VARIANT, MAIN_BRANCH, RESEARCH_BRANCH, HarnessError, RepoPaths, current_branch, gcloud_project, origin_owner, repo_root
from .exporter import export_run
from .git_ops import maybe_commit, require_branch
from .hypotheses import create_hypothesis, list_hypotheses, load_hypothesis
from .models import Profile
from .providers.base import RunRequest, build_provider
from .runs import create_run, iter_run_records, load_metrics_if_present, load_run_record, parse_run_ref, run_paths
from .ui import RunMonitor, emit


app = typer.Typer(no_args_is_help=True, rich_markup_mode="rich")
repo_app = typer.Typer(no_args_is_help=True)
hypothesis_app = typer.Typer(no_args_is_help=True)
run_app = typer.Typer(no_args_is_help=True)
export_app = typer.Typer(no_args_is_help=True)
app.add_typer(repo_app, name="repo")
app.add_typer(hypothesis_app, name="hypothesis")
app.add_typer(run_app, name="run")
app.add_typer(export_app, name="export")


class AppState:
    def __init__(self, repo_root_path: Path, json_output: bool) -> None:
        self.repo_root = repo_root_path
        self.paths = RepoPaths(repo_root_path)
        self.json_output = json_output
        self.console = Console()


@app.callback()
def callback(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    ctx.obj = AppState(repo_root(), json_output)


def state(ctx: typer.Context) -> AppState:
    app_state = ctx.obj
    if not isinstance(app_state, AppState):
        raise RuntimeError("CLI state is not initialized.")
    return app_state


def ensure_profile(paths: RepoPaths, repo_root_path: Path) -> Profile:
    paths.ensure_base_layout()
    if not paths.profile_path.exists():
        owner = origin_owner(repo_root_path)
        profile = Profile(author=owner, github_id=owner)
        paths.profile_path.write_text(profile.to_toml(), encoding="utf-8")
        return profile
    return Profile.from_path(paths.profile_path)


def ensure_defaults(paths: RepoPaths, repo_root_path: Path) -> None:
    paths.ensure_base_layout()
    if not paths.research_readme.exists():
        paths.research_readme.write_text(
            "# Research Harness\n\nRun `uv run pgolf repo bootstrap-research` to refresh defaults.\n",
            encoding="utf-8",
        )
    if not paths.profile_path.exists():
        owner = origin_owner(repo_root_path)
        paths.profile_path.write_text(Profile(author=owner, github_id=owner).to_toml(), encoding="utf-8")
    if not (paths.providers_dir / "gcp.toml").exists():
        project = gcloud_project() or "CHANGEME"
        default_text = "\n".join(
            [
                "[default]",
                f'project = "{project}"',
                'image_family = "common-cu128-ubuntu-2204-nvidia-570"',
                'image_project = "deeplearning-platform-release"',
                'container_image = "runpod/parameter-golf"',
                'staging_bucket = "CHANGEME_BUCKET"',
                'staging_prefix = "pgolf/runs"',
                "cache_disk_size_gb = 2000",
                'cache_disk_type = "pd-ssd"',
                'cache_mount_host = "/mnt/pgolf-cache"',
                'cache_mount_container = "/data"',
                "assign_external_ip = true",
                "startup_timeout_seconds = 1200",
                "ssh_timeout_seconds = 1200",
                f'ssh_user = "{Path.home().name}"',
                "",
                "[presets.h100x1-spot]",
                'machine_type = "a3-highgpu-1g"',
                'provisioning_model = "SPOT"',
                "nproc_per_node = 1",
                'shm_size = "16g"',
                'max_run_duration = "6h"',
                'zones = ["us-central1-c"]',
                "",
                "[presets.h100x8-spot]",
                'machine_type = "a3-highgpu-8g"',
                'provisioning_model = "SPOT"',
                "nproc_per_node = 8",
                'shm_size = "64g"',
                'max_run_duration = "6h"',
                'zones = ["us-central1-c"]',
                "",
            ]
        )
        (paths.providers_dir / "gcp.toml").write_text(default_text, encoding="utf-8")


@repo_app.command("bootstrap-research")
def bootstrap_research(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    if current_branch(app_state.repo_root) != RESEARCH_BRANCH:
        raise HarnessError(f"Bootstrap must run from branch {RESEARCH_BRANCH!r}.")
    ensure_defaults(app_state.paths, app_state.repo_root)
    result = {
        "branch": current_branch(app_state.repo_root),
        "research_dir": str(app_state.paths.research_dir),
        "profile": str(app_state.paths.profile_path),
        "gcp_config": str(app_state.paths.providers_dir / "gcp.toml"),
    }
    emit(app_state.console, json_output=app_state.json_output, data=result)


@hypothesis_app.command("create")
def create(
    ctx: typer.Context,
    slug: str,
    title: str = typer.Option(..., "--title", help="Human-friendly title."),
    objective: str = typer.Option("", "--objective", help="Hypothesis objective."),
    commit: bool | None = typer.Option(None, "--commit/--no-commit", help="Commit the new hypothesis on research."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    require_branch(app_state.repo_root, RESEARCH_BRANCH)
    ensure_defaults(app_state.paths, app_state.repo_root)
    hypothesis_dir = create_hypothesis(
        repo_root=app_state.repo_root,
        repo_paths=app_state.paths,
        slug=slug,
        title=title,
        objective=objective,
        main_branch=MAIN_BRANCH,
    )
    committed = maybe_commit(
        app_state.repo_root,
        paths=[hypothesis_dir],
        message=f"research: create hypothesis {hypothesis_dir.name}",
        decision=commit,
        console=app_state.console,
    )
    emit(
        app_state.console,
        json_output=app_state.json_output,
        data={"hypothesis_dir": str(hypothesis_dir), "committed": committed},
    )


@hypothesis_app.command("list")
def list_command(
    ctx: typer.Context,
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    ensure_defaults(app_state.paths, app_state.repo_root)
    summaries = list_hypotheses(app_state.paths)
    if app_state.json_output:
        emit(app_state.console, json_output=True, data=[asdict(item) for item in summaries])
        return
    table = Table(title="Hypotheses")
    table.add_column("Slug", style="cyan")
    table.add_column("Title")
    table.add_column("Created")
    table.add_column("Latest Run")
    table.add_column("Status")
    table.add_column("Latest val_bpb")
    for item in summaries:
        table.add_row(
            item.slug,
            item.title,
            item.created_at,
            item.latest_run_id or "-",
            item.latest_status or "-",
            "-" if item.latest_val_bpb is None else f"{item.latest_val_bpb:.6f}",
        )
    app_state.console.print(table)


@run_app.command("launch")
def launch(
    ctx: typer.Context,
    slug: str,
    preset: str = typer.Option(..., "--preset", help="Provider preset, for example gcp:h100x1-spot."),
    variant: str = typer.Option(DEFAULT_VARIANT, "--variant", help="Dataset/tokenizer variant."),
    train_shards: int = typer.Option(DEFAULT_TRAIN_SHARDS, "--train-shards", help="Number of train shards to ensure on cache."),
    env: list[str] = typer.Option([], "--env", help="Extra KEY=VALUE env overrides.", metavar="KEY=VALUE"),
    zone: str | None = typer.Option(None, "--zone", help="Override the provider zone."),
    keep_vm: bool = typer.Option(False, "--keep-vm", help="Keep the VM running after completion."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only materialize run metadata and provider plan."),
    commit: bool | None = typer.Option(None, "--commit/--no-commit", help="Commit the completed run snapshot on research."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    from .core import parse_key_value_pairs

    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    require_branch(app_state.repo_root, RESEARCH_BRANCH)
    hypothesis = load_hypothesis(app_state.paths, slug)
    env_overrides = {**hypothesis.default_env, **parse_key_value_pairs(env)}
    run_record, run_record_paths = create_run(
        repo_root=app_state.repo_root,
        repo_paths=app_state.paths,
        hypothesis=hypothesis,
        preset=preset,
        variant=variant,
        train_shards=train_shards,
        env=env_overrides,
        keep_vm=keep_vm,
        requested_zone=zone,
    )
    provider_name = preset.split(":", 1)[0] if ":" in preset else "gcp"
    provider = build_provider(provider_name, repo_root=app_state.repo_root, repo_paths=app_state.paths)
    monitor = None if app_state.json_output else RunMonitor(app_state.console, enabled=True)
    try:
        provider_data = provider.launch(
            RunRequest(
                hypothesis=hypothesis,
                record=run_record,
                run_paths=run_record_paths,
                dry_run=dry_run,
                keep_vm=keep_vm,
                requested_zone=zone,
            ),
            console=app_state.console,
            monitor=monitor,
        )
    finally:
        if monitor is not None:
            monitor.stop()
    committed = maybe_commit(
        app_state.repo_root,
        paths=[run_record_paths.root],
        message=f"research: add run {run_record.run_id} to {slug}",
        decision=commit,
        console=app_state.console,
    )
    run_record = load_run_record(run_record_paths.run_json)
    metrics = load_metrics_if_present(run_record_paths.metrics_json) or {}
    emit(
        app_state.console,
        json_output=app_state.json_output,
        data={
            "run_id": run_record.run_id,
            "status": run_record.status,
            "provider": provider_data,
            "metrics": metrics.get("final", {}),
            "run_dir": str(run_record_paths.root),
            "committed": committed,
        },
    )


@run_app.command("inspect")
def inspect(
    ctx: typer.Context,
    slug: str,
    run_id: str,
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    paths = run_paths(app_state.paths, slug, run_id)
    if not paths.run_json.exists():
        raise HarnessError(f"Run {slug}:{run_id} does not exist.")
    record = load_run_record(paths.run_json)
    metrics = load_metrics_if_present(paths.metrics_json) or {}
    provider = load_metrics_if_present(paths.provider_json) or {}
    if app_state.json_output:
        emit(
            app_state.console,
            json_output=True,
            data={"record": asdict(record), "metrics": metrics, "provider": provider, "run_dir": str(paths.root)},
        )
        return
    table = Table(title=f"Run {slug}:{run_id}")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    final = metrics.get("final", {})
    rows = [
        ("Status", record.status),
        ("Preset", record.preset),
        ("Zone", record.selected_zone or "-"),
        ("Variant", record.variant),
        ("Train shards", str(record.train_shards)),
        ("Code SHA256", record.code_sha256),
        ("Final val_loss", str(final.get("val_loss", "-"))),
        ("Final val_bpb", str(final.get("val_bpb", "-"))),
        ("Submission size", str(metrics.get("submission_size_bytes", "-"))),
        ("Run dir", str(paths.root)),
    ]
    for key, value in rows:
        table.add_row(key, value)
    app_state.console.print(table)


@app.command("compare")
def compare(
    ctx: typer.Context,
    run_refs: list[str] = typer.Argument([], help="Run refs in slug:run_id form."),
    hypothesis: str | None = typer.Option(None, "--hypothesis", help="Compare all runs in one hypothesis."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    selected: list[tuple[str, str]] = []
    if hypothesis:
        selected.extend((hypothesis, record.run_id) for record in iter_run_records(app_state.paths, hypothesis))
    selected.extend(parse_run_ref(item) for item in run_refs)
    if not selected:
        raise HarnessError("Provide run refs or --hypothesis.")
    rows: list[dict[str, object]] = []
    for slug, run_id in selected:
        paths = run_paths(app_state.paths, slug, run_id)
        record = load_run_record(paths.run_json)
        metrics = load_metrics_if_present(paths.metrics_json) or {}
        final = metrics.get("final", {})
        latest_val = metrics.get("latest_val") or {}
        rows.append(
            {
                "run_ref": f"{slug}:{run_id}",
                "status": record.status,
                "preset": record.preset,
                "zone": record.selected_zone,
                "val_loss": final.get("val_loss"),
                "val_bpb": final.get("val_bpb"),
                "submission_size_bytes": metrics.get("submission_size_bytes"),
                "last_val_step": latest_val.get("step"),
            }
        )
    if app_state.json_output:
        emit(app_state.console, json_output=True, data=rows)
        return
    table = Table(title="Run Comparison")
    columns = ["run_ref", "status", "preset", "zone", "val_loss", "val_bpb", "submission_size_bytes", "last_val_step"]
    for column in columns:
        table.add_column(column, style="cyan" if column == "run_ref" else "")
    for row in rows:
        table.add_row(*(str(row[column]) if row[column] is not None else "-" for column in columns))
    app_state.console.print(table)


@export_app.command("run")
def export_run_command(
    ctx: typer.Context,
    slug: str,
    run_id: str,
    track: str = typer.Option(..., "--track", help="Destination records track."),
    record_name: str = typer.Option(..., "--record-name", help="Directory name under records/<track>/."),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    app_state = state(ctx)
    app_state.json_output = app_state.json_output or json_output
    ensure_defaults(app_state.paths, app_state.repo_root)
    profile = ensure_profile(app_state.paths, app_state.repo_root)
    hypothesis = load_hypothesis(app_state.paths, slug)
    record = load_run_record(run_paths(app_state.paths, slug, run_id).run_json)
    result = export_run(
        repo_root=app_state.repo_root,
        repo_paths=app_state.paths,
        profile=profile,
        hypothesis=hypothesis,
        run=record,
        run_paths=run_paths(app_state.paths, slug, run_id),
        track=track,
        record_name=record_name,
        commit=True,
    )
    emit(app_state.console, json_output=app_state.json_output, data=result)


def main() -> None:
    try:
        app()
    except HarnessError as exc:
        Console().print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    main()
