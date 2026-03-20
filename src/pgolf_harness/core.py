from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


TIMESTAMP_FMT = "%Y%m%d-%H%M%S"
RESEARCH_BRANCH = "research"
MAIN_BRANCH = "main"
RUNPOD_IMAGE = "runpod/parameter-golf"
DEFAULT_VARIANT = "sp1024"
DEFAULT_TRAIN_SHARDS = 80


class HarnessError(RuntimeError):
    """Raised when the harness cannot complete an action safely."""


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


def iso_now() -> str:
    return utc_now().isoformat().replace("+00:00", "Z")


def compact_timestamp() -> str:
    return utc_now().strftime(TIMESTAMP_FMT)


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-").lower()
    if not slug:
        raise HarnessError("Expected a non-empty slug.")
    return slug


def json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def dumps_json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, default=json_default)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_json(data) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def parse_key_value_pairs(values: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise HarnessError(f"Expected KEY=VALUE, got {item!r}.")
        key, value = item.split("=", 1)
        if not key:
            raise HarnessError(f"Expected KEY=VALUE, got {item!r}.")
        env[key] = value
    return env


def run_command(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    capture_output: bool = True,
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=capture_output,
        text=True,
    )
    if check and completed.returncode != 0:
        stderr = completed.stderr.strip()
        stdout = completed.stdout.strip()
        details = stderr or stdout or f"exit code {completed.returncode}"
        raise HarnessError(f"Command failed: {' '.join(cmd)}\n{details}")
    return completed


def git(repo_root: Path, *args: str, check: bool = True, capture_output: bool = True) -> subprocess.CompletedProcess[str]:
    return run_command(["git", *args], cwd=repo_root, check=check, capture_output=capture_output)


def git_config(repo_root: Path, key: str) -> str | None:
    completed = git(repo_root, "config", "--get", key, check=False)
    value = completed.stdout.strip()
    if completed.returncode != 0 or not value:
        return None
    return value


def repo_root(start: Path | None = None) -> Path:
    working_dir = start or Path.cwd()
    output = git(working_dir, "rev-parse", "--show-toplevel").stdout.strip()
    return Path(output)


def current_branch(repo: Path) -> str:
    return git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()


def branch_exists(repo: Path, branch: str) -> bool:
    return git(repo, "show-ref", "--verify", f"refs/heads/{branch}", check=False).returncode == 0


def head_commit(repo: Path, ref: str = "HEAD") -> str:
    return git(repo, "rev-parse", ref).stdout.strip()


def read_file_from_branch(repo: Path, branch: str, relative_path: str | Path) -> str:
    ref = f"{branch}:{Path(relative_path).as_posix()}"
    return git(repo, "show", ref).stdout


def gcloud_project() -> str | None:
    completed = run_command(
        ["gcloud", "config", "get-value", "project"],
        check=False,
        capture_output=True,
    )
    project = completed.stdout.strip()
    if completed.returncode != 0 or project in {"", "(unset)"}:
        return None
    return project


def origin_owner(repo: Path) -> str:
    url = git(repo, "remote", "get-url", "origin").stdout.strip()
    if url.startswith("git@github.com:"):
        owner_repo = url.split(":", 1)[1]
        owner = owner_repo.split("/", 1)[0]
        if owner:
            return owner
    parsed = urlparse(url)
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) >= 2:
        return parts[0]
    raise HarnessError(f"Could not infer GitHub owner from remote URL: {url}")


def git_commit_identity(repo_root: Path) -> tuple[str, str]:
    name = git_config(repo_root, "user.name")
    email = git_config(repo_root, "user.email")
    if name and email:
        return name, email
    owner = origin_owner(repo_root)
    return owner, f"{owner}@users.noreply.github.com"


def git_commit(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    name, email = git_commit_identity(repo_root)
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": name,
            "GIT_AUTHOR_EMAIL": email,
            "GIT_COMMITTER_NAME": name,
            "GIT_COMMITTER_EMAIL": email,
        }
    )
    return run_command(["git", "commit", *args], cwd=repo_root, env=env)


def ensure_removed(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


class RepoPaths:
    def __init__(self, root: Path):
        self.root = root
        self.research_dir = root / "research"
        self.hypotheses_dir = self.research_dir / "hypotheses"
        self.providers_dir = self.research_dir / "providers"
        self.profile_path = self.research_dir / "profile.toml"
        self.research_readme = self.research_dir / "README.md"
        self.logs_dir = root / ".logs"
        self.misc_dir = root / ".misc"
        self.worktrees_dir = self.misc_dir / "worktrees"
        self.bundle_dir = self.misc_dir / "bundles"

    def hypothesis_dir(self, slug: str) -> Path:
        return self.hypotheses_dir / slug

    def hypothesis_runs_dir(self, slug: str) -> Path:
        return self.hypothesis_dir(slug) / "runs"

    def run_dir(self, slug: str, run_id: str) -> Path:
        return self.hypothesis_runs_dir(slug) / run_id

    def ensure_base_layout(self) -> None:
        self.research_dir.mkdir(parents=True, exist_ok=True)
        self.hypotheses_dir.mkdir(parents=True, exist_ok=True)
        self.providers_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.misc_dir.mkdir(parents=True, exist_ok=True)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        self.bundle_dir.mkdir(parents=True, exist_ok=True)


def serialize_toml_value(value: str | int | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def dedent_strip(text: str) -> str:
    return text.strip() + "\n"
