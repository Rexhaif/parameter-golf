# Research Harness

This branch hosts the Parameter Golf research harness and all visible hypotheses.

## Layout

- `research/hypotheses/<slug>/` contains one mutable hypothesis workspace.
- `research/hypotheses/<slug>/runs/<run_id>/` contains frozen run snapshots, logs, telemetry, and provenance.
- `research/providers/gcp.toml` configures the GCP backend.
- `research/profile.toml` provides export metadata defaults.

## Core Commands

```bash
uv sync
uv run pgolf hypothesis create <slug> --title "..."
uv run pgolf run launch <slug> --preset gcp:h100x1-spot
uv run pgolf export run <slug> <run_id> --track track_10min_16mb --record-name 2026-03-19_Name
```
