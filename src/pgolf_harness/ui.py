from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .runs import RunLogAccumulator


def emit(console: Console, *, json_output: bool, data: Any) -> None:
    if json_output:
        from .core import dumps_json

        console.print(dumps_json(data))
    else:
        console.print(data)


class RunMonitor:
    def __init__(self, console: Console, *, enabled: bool) -> None:
        self.console = console
        self.enabled = enabled and console.is_terminal
        self.parser = RunLogAccumulator()
        self.status = "Preparing remote run"
        self.details = "Waiting for provider actions"
        self.lines: deque[str] = deque(maxlen=16)
        self.live: Live | None = None
        if self.enabled:
            self.live = Live(self.render(), console=console, refresh_per_second=4)
            self.live.start()

    def stop(self) -> None:
        if self.live is not None:
            self.live.stop()

    def set_status(self, status: str, details: str | None = None) -> None:
        self.status = status
        if details is not None:
            self.details = details
        self.refresh()

    def consume(self, line: str) -> None:
        clean = line.rstrip("\n")
        self.lines.append(clean)
        self.parser.consume(clean)
        if not self.enabled:
            self.console.print(clean)
        self.refresh()

    def refresh(self) -> None:
        if self.live is not None:
            self.live.update(self.render())

    def render(self) -> Group:
        summary = Table.grid(padding=(0, 2))
        summary.add_column(style="bold cyan")
        summary.add_column()
        summary.add_row("Status", self.status)
        summary.add_row("Details", self.details)
        latest_train = self.parser.summary.get("latest_train") or {}
        latest_val = self.parser.summary.get("latest_val") or {}
        final = self.parser.summary.get("final") or {}
        summary.add_row("Latest train", _format_metric_point(latest_train, "train_loss"))
        summary.add_row("Latest val", _format_metric_point(latest_val, "val_bpb"))
        summary.add_row(
            "Final exact",
            f"val_loss={final.get('val_loss', 'n/a')} val_bpb={final.get('val_bpb', 'n/a')}",
        )
        log_text = Text("\n".join(self.lines) or "(no output yet)", overflow="fold")
        return Group(
            Panel(summary, title="Run Status", border_style="cyan"),
            Panel(log_text, title="Live Output", border_style="magenta"),
        )


def _format_metric_point(point: dict[str, Any], key: str) -> str:
    if not point:
        return "n/a"
    value = point.get(key, "n/a")
    step = point.get("step", "n/a")
    return f"step={step} {key}={value}"
