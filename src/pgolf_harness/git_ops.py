from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path

from rich.console import Console
from rich.prompt import Confirm

from .core import HarnessError, RepoPaths, branch_exists, current_branch, git, git_commit, slugify


def require_branch(repo_root: Path, branch: str) -> None:
    actual = current_branch(repo_root)
    if actual != branch:
        raise HarnessError(f"This command must run from branch {branch!r}, currently on {actual!r}.")


def maybe_commit(
    repo_root: Path,
    *,
    paths: list[Path],
    message: str,
    decision: bool | None,
    console: Console,
) -> bool:
    if decision is None:
        decision = console.is_terminal and Confirm.ask(f"Commit research changes now?\n[dim]{message}[/dim]", default=False)
    if not decision:
        return False
    relative_paths = [str(path.relative_to(repo_root)) for path in paths]
    git(repo_root, "add", "--", *relative_paths)
    status = git(repo_root, "status", "--porcelain", "--", *relative_paths).stdout.strip()
    if not status:
        return False
    git_commit(repo_root, "-m", message, "--", *relative_paths)
    return True


def unique_branch_name(repo_root: Path, desired: str) -> str:
    if not branch_exists(repo_root, desired):
        return desired
    counter = 2
    while branch_exists(repo_root, f"{desired}-{counter}"):
        counter += 1
    return f"{desired}-{counter}"


@contextmanager
def temporary_submit_worktree(
    repo_root: Path,
    repo_paths: RepoPaths,
    *,
    base_branch: str,
    desired_branch: str,
) -> tuple[str, Path]:
    branch = unique_branch_name(repo_root, desired_branch)
    worktree_name = slugify(branch.replace("/", "-"))
    worktree_path = repo_paths.worktrees_dir / worktree_name
    if worktree_path.exists():
        shutil.rmtree(worktree_path)
    git(repo_root, "worktree", "add", "-b", branch, str(worktree_path), base_branch)
    try:
        yield branch, worktree_path
    finally:
        git(repo_root, "worktree", "remove", "--force", str(worktree_path), check=False)
