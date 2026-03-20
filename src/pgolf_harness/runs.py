from __future__ import annotations

import json
import secrets
import re
from collections import deque
from dataclasses import asdict
from pathlib import Path

from .core import HarnessError, RepoPaths, compact_timestamp, current_branch, head_commit, iso_now, sha256_file, sha256_text, write_json
from .models import HypothesisConfig, RunPaths, RunRecord


TRAIN_STEP_RE = re.compile(
    r"^step:(?P<step>\d+)/(?P<iterations>\d+) train_loss:(?P<train_loss>-?\d+(?:\.\d+)?) "
    r"train_time:(?P<train_time_ms>\d+)ms step_avg:(?P<step_avg_ms>-?\d+(?:\.\d+)?)ms$"
)
VAL_STEP_RE = re.compile(
    r"^step:(?P<step>\d+)/(?P<iterations>\d+) val_loss:(?P<val_loss>-?\d+(?:\.\d+)?) "
    r"val_bpb:(?P<val_bpb>-?\d+(?:\.\d+)?) train_time:(?P<train_time_ms>\d+)ms "
    r"step_avg:(?P<step_avg_ms>-?\d+(?:\.\d+)?)ms$"
)
FINAL_RE = re.compile(
    r"^final_int8_zlib_roundtrip val_loss:(?P<val_loss>-?\d+(?:\.\d+)?) "
    r"val_bpb:(?P<val_bpb>-?\d+(?:\.\d+)?) eval_time:(?P<eval_time_ms>\d+)ms$"
)
FINAL_EXACT_RE = re.compile(
    r"^final_int8_zlib_roundtrip_exact val_loss:(?P<val_loss>-?\d+(?:\.\d+)?) "
    r"val_bpb:(?P<val_bpb>-?\d+(?:\.\d+)?)$"
)
SERIALIZED_RE = re.compile(r"^Serialized model int8\+zlib: (?P<bytes>\d+) bytes")
CODE_SIZE_RE = re.compile(r"^Code size: (?P<bytes>\d+) bytes$")
TOTAL_SIZE_RE = re.compile(r"^Total submission size int8\+zlib: (?P<bytes>\d+) bytes$")
PEAK_MEMORY_RE = re.compile(
    r"^peak memory allocated: (?P<allocated>\d+) MiB reserved: (?P<reserved>\d+) MiB$"
)
TRAIN_SHARDS_RE = re.compile(r"^train_loader:dataset:(?P<dataset>\S+) train_shards:(?P<train_shards>\d+)$")
SEED_RE = re.compile(r"^seed:(?P<seed>\d+)$")


class RunLogAccumulator:
    def __init__(self) -> None:
        self.train_series: list[dict[str, float | int]] = []
        self.val_series: list[dict[str, float | int]] = []
        self.summary: dict[str, object] = {
            "final": {},
            "latest_train": None,
            "latest_val": None,
        }

    def consume(self, line: str) -> None:
        line = line.rstrip("\n")
        if not line:
            return
        if match := TRAIN_STEP_RE.match(line):
            point = {
                "step": int(match["step"]),
                "iterations": int(match["iterations"]),
                "train_loss": float(match["train_loss"]),
                "train_time_ms": int(match["train_time_ms"]),
                "step_avg_ms": float(match["step_avg_ms"]),
            }
            self.train_series.append(point)
            self.summary["latest_train"] = point
            return
        if match := VAL_STEP_RE.match(line):
            point = {
                "step": int(match["step"]),
                "iterations": int(match["iterations"]),
                "val_loss": float(match["val_loss"]),
                "val_bpb": float(match["val_bpb"]),
                "train_time_ms": int(match["train_time_ms"]),
                "step_avg_ms": float(match["step_avg_ms"]),
            }
            self.val_series.append(point)
            self.summary["latest_val"] = point
            return
        if match := FINAL_RE.match(line):
            final = dict(self.summary.get("final", {}))
            final["rounded_val_loss"] = float(match["val_loss"])
            final["rounded_val_bpb"] = float(match["val_bpb"])
            final["eval_time_ms"] = int(match["eval_time_ms"])
            self.summary["final"] = final
            return
        if match := FINAL_EXACT_RE.match(line):
            final = dict(self.summary.get("final", {}))
            final["val_loss"] = float(match["val_loss"])
            final["val_bpb"] = float(match["val_bpb"])
            self.summary["final"] = final
            return
        if match := SERIALIZED_RE.match(line):
            self.summary["quantized_model_bytes"] = int(match["bytes"])
            return
        if match := CODE_SIZE_RE.match(line):
            self.summary["code_size_bytes"] = int(match["bytes"])
            return
        if match := TOTAL_SIZE_RE.match(line):
            self.summary["submission_size_bytes"] = int(match["bytes"])
            return
        if match := PEAK_MEMORY_RE.match(line):
            self.summary["peak_memory_mib"] = {
                "allocated": int(match["allocated"]),
                "reserved": int(match["reserved"]),
            }
            return
        if match := TRAIN_SHARDS_RE.match(line):
            self.summary["dataset"] = match["dataset"]
            self.summary["train_shards"] = int(match["train_shards"])
            return
        if match := SEED_RE.match(line):
            self.summary["seed"] = int(match["seed"])

    def to_dict(self) -> dict[str, object]:
        return {
            "train_series": self.train_series,
            "val_series": self.val_series,
            **self.summary,
        }


def parse_train_log_text(text: str) -> dict[str, object]:
    parser = RunLogAccumulator()
    for line in text.splitlines():
        parser.consume(line)
    return parser.to_dict()


def load_metrics_if_present(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def run_paths(repo_paths: RepoPaths, slug: str, run_id: str) -> RunPaths:
    root = repo_paths.run_dir(slug, run_id)
    code_dir = root / "code"
    return RunPaths(
        root=root,
        code_dir=code_dir,
        code_path=code_dir / "train_gpt.py",
        run_json=root / "run.json",
        metrics_json=root / "metrics.json",
        events_jsonl=root / "events.jsonl",
        provider_json=root / "provider.json",
        stdout_log=root / "stdout.log",
        train_log=root / "train.log",
        gpu_telemetry=root / "gpu_telemetry.csv",
        exit_status_json=root / "exit_status.json",
    )


def create_run(
    *,
    repo_root: Path,
    repo_paths: RepoPaths,
    hypothesis: HypothesisConfig,
    preset: str,
    variant: str,
    train_shards: int,
    env: dict[str, str],
    keep_vm: bool,
    requested_zone: str | None,
) -> tuple[RunRecord, RunPaths]:
    run_id = f"{compact_timestamp()}-{secrets.token_hex(2)}"
    paths = run_paths(repo_paths, hypothesis.slug, run_id)
    if paths.root.exists():
        raise HarnessError(f"Run {run_id!r} already exists for {hypothesis.slug!r}.")
    paths.code_dir.mkdir(parents=True, exist_ok=False)
    hypothesis_train_script = repo_paths.hypothesis_dir(hypothesis.slug) / hypothesis.base_entrypoint
    if not hypothesis_train_script.exists():
        raise HarnessError(f"Missing hypothesis entrypoint: {hypothesis_train_script}")
    paths.code_path.write_text(hypothesis_train_script.read_text(encoding="utf-8"), encoding="utf-8")
    code_hash = sha256_file(paths.code_path)
    launch_command = f"torchrun --standalone --nproc_per_node={{nproc_per_node}} {hypothesis.base_entrypoint}"
    fingerprint_source = json.dumps(
        {
            "code_sha256": code_hash,
            "env": env,
            "preset": preset,
            "variant": variant,
            "train_shards": train_shards,
        },
        sort_keys=True,
    )
    record = RunRecord(
        run_id=run_id,
        hypothesis_slug=hypothesis.slug,
        created_at=iso_now(),
        started_at=None,
        finished_at=None,
        status="prepared",
        provider="gcp",
        preset=preset,
        variant=variant,
        train_shards=train_shards,
        git_branch=current_branch(repo_root),
        git_commit=head_commit(repo_root),
        main_commit=head_commit(repo_root, "main"),
        code_sha256=code_hash,
        content_fingerprint=sha256_text(fingerprint_source),
        train_entrypoint=hypothesis.base_entrypoint,
        launch_command=launch_command,
        env=env,
        keep_vm=keep_vm,
        requested_zone=requested_zone,
    )
    write_json(paths.run_json, asdict(record))
    paths.metrics_json.write_text("{}\n", encoding="utf-8")
    paths.events_jsonl.write_text("", encoding="utf-8")
    paths.stdout_log.write_text("", encoding="utf-8")
    return record, paths


def save_run_record(paths: RunPaths, record: RunRecord) -> None:
    write_json(paths.run_json, asdict(record))


def append_event(events_path: Path, kind: str, message: str, **payload: object) -> None:
    event = {
        "timestamp": iso_now(),
        "kind": kind,
        "message": message,
        **payload,
    }
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def finalize_metrics(paths: RunPaths, train_log_text: str) -> dict[str, object]:
    metrics = parse_train_log_text(train_log_text)
    write_json(paths.metrics_json, metrics)
    return metrics


def load_run_record(path: Path) -> RunRecord:
    return RunRecord.from_path(path)


def latest_run_record(repo_paths: RepoPaths, slug: str) -> RunRecord | None:
    runs_dir = repo_paths.hypothesis_runs_dir(slug)
    if not runs_dir.exists():
        return None
    records: list[RunRecord] = []
    for candidate in sorted(runs_dir.iterdir()):
        run_json = candidate / "run.json"
        if run_json.exists():
            records.append(RunRecord.from_path(run_json))
    if not records:
        return None
    return sorted(records, key=lambda record: record.created_at)[-1]


def iter_run_records(repo_paths: RepoPaths, slug: str) -> list[RunRecord]:
    runs_dir = repo_paths.hypothesis_runs_dir(slug)
    if not runs_dir.exists():
        return []
    records: list[RunRecord] = []
    for candidate in sorted(runs_dir.iterdir()):
        run_json = candidate / "run.json"
        if run_json.exists():
            records.append(RunRecord.from_path(run_json))
    return sorted(records, key=lambda record: record.created_at)


def parse_run_ref(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise HarnessError(f"Run reference must be hypothesis:run_id, got {value!r}.")
    slug, run_id = value.split(":", 1)
    if not slug or not run_id:
        raise HarnessError(f"Run reference must be hypothesis:run_id, got {value!r}.")
    return slug, run_id


def tail_lines(path: Path, max_lines: int = 20) -> list[str]:
    if not path.exists():
        return []
    window = deque(maxlen=max_lines)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            window.append(line.rstrip("\n"))
    return list(window)
