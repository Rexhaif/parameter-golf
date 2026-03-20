from __future__ import annotations

from pathlib import Path

from pgolf_harness.runs import parse_train_log_text


def test_parse_existing_train_log_extracts_final_metrics() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    log_path = repo_root / "records" / "track_10min_16mb" / "2026-03-17_NaiveBaseline" / "train.log"
    metrics = parse_train_log_text(log_path.read_text(encoding="utf-8"))

    assert metrics["final"]["val_loss"] == 2.07269931
    assert metrics["final"]["val_bpb"] == 1.2243657
    assert metrics["submission_size_bytes"] == 15863489
    assert metrics["code_size_bytes"] == 47642
    assert metrics["latest_val"]["step"] == 13780
