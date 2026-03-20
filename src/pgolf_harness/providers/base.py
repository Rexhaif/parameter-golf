from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from ..core import RepoPaths
from ..models import GcpConfig, HypothesisConfig, RunPaths, RunRecord
from ..ui import RunMonitor


@dataclass
class RunRequest:
    hypothesis: HypothesisConfig
    record: RunRecord
    run_paths: RunPaths
    dry_run: bool
    keep_vm: bool
    requested_zone: str | None


class Provider(ABC):
    name: str

    @abstractmethod
    def launch(self, request: RunRequest, *, console: Console, monitor: RunMonitor | None) -> dict[str, object]:
        raise NotImplementedError


def build_provider(name: str, *, repo_root: Path, repo_paths: RepoPaths) -> Provider:
    if name != "gcp":
        raise ValueError(f"Unsupported provider {name!r}")
    from .gcp import GcpProvider

    config = GcpConfig.from_path(repo_paths.providers_dir / "gcp.toml")
    return GcpProvider(repo_root=repo_root, repo_paths=repo_paths, config=config)
