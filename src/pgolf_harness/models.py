from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import tomllib

from .core import DEFAULT_TRAIN_SHARDS, DEFAULT_VARIANT, RUNPOD_IMAGE, dumps_json, serialize_toml_value


@dataclass
class Profile:
    author: str
    github_id: str

    def to_toml(self) -> str:
        return "\n".join(
            [
                f"author = {serialize_toml_value(self.author)}",
                f"github_id = {serialize_toml_value(self.github_id)}",
                "",
            ]
        )

    @classmethod
    def from_path(cls, path: Path) -> "Profile":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls(author=data["author"], github_id=data["github_id"])


@dataclass
class HypothesisConfig:
    slug: str
    title: str
    objective: str
    created_at: str
    created_from_branch: str
    created_from_commit: str
    default_variant: str = DEFAULT_VARIANT
    default_train_shards: int = DEFAULT_TRAIN_SHARDS
    base_entrypoint: str = "train_gpt.py"
    default_env: dict[str, str] = field(default_factory=dict)

    def to_toml(self) -> str:
        lines = [
            f"slug = {serialize_toml_value(self.slug)}",
            f"title = {serialize_toml_value(self.title)}",
            f"objective = {serialize_toml_value(self.objective)}",
            f"created_at = {serialize_toml_value(self.created_at)}",
            f"created_from_branch = {serialize_toml_value(self.created_from_branch)}",
            f"created_from_commit = {serialize_toml_value(self.created_from_commit)}",
            f"default_variant = {serialize_toml_value(self.default_variant)}",
            f"default_train_shards = {serialize_toml_value(self.default_train_shards)}",
            f"base_entrypoint = {serialize_toml_value(self.base_entrypoint)}",
            "",
            "[env]",
        ]
        for key in sorted(self.default_env):
            lines.append(f"{key} = {serialize_toml_value(self.default_env[key])}")
        lines.append("")
        return "\n".join(lines)

    @classmethod
    def from_path(cls, path: Path) -> "HypothesisConfig":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        env = dict(data.get("env", {}))
        return cls(
            slug=data["slug"],
            title=data["title"],
            objective=data["objective"],
            created_at=data["created_at"],
            created_from_branch=data["created_from_branch"],
            created_from_commit=data["created_from_commit"],
            default_variant=data.get("default_variant", DEFAULT_VARIANT),
            default_train_shards=int(data.get("default_train_shards", DEFAULT_TRAIN_SHARDS)),
            base_entrypoint=data.get("base_entrypoint", "train_gpt.py"),
            default_env=env,
        )


@dataclass
class RunRecord:
    run_id: str
    hypothesis_slug: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    status: str
    provider: str
    preset: str
    variant: str
    train_shards: int
    git_branch: str
    git_commit: str
    main_commit: str
    code_sha256: str
    content_fingerprint: str
    train_entrypoint: str
    launch_command: str
    env: dict[str, str] = field(default_factory=dict)
    keep_vm: bool = False
    requested_zone: str | None = None
    selected_zone: str | None = None
    error: str | None = None

    def to_json(self) -> str:
        return dumps_json(asdict(self))

    @classmethod
    def from_path(cls, path: Path) -> "RunRecord":
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)


@dataclass
class RunPaths:
    root: Path
    code_dir: Path
    code_path: Path
    run_json: Path
    metrics_json: Path
    events_jsonl: Path
    provider_json: Path
    stdout_log: Path
    train_log: Path
    gpu_telemetry: Path
    exit_status_json: Path


@dataclass
class GcpPreset:
    machine_type: str
    provisioning_model: str
    nproc_per_node: int
    shm_size: str
    zones: list[str]
    max_run_duration: str


@dataclass
class GcpConfig:
    project: str
    image_family: str
    image_project: str
    container_image: str
    staging_bucket: str
    staging_prefix: str
    cache_disk_size_gb: int
    cache_disk_type: str
    cache_mount_host: str
    cache_mount_container: str
    assign_external_ip: bool
    startup_timeout_seconds: int
    ssh_timeout_seconds: int
    ssh_user: str
    presets: dict[str, GcpPreset]

    @classmethod
    def from_path(cls, path: Path) -> "GcpConfig":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        base = data["default"]
        presets = {
            name: GcpPreset(
                machine_type=preset["machine_type"],
                provisioning_model=preset["provisioning_model"],
                nproc_per_node=int(preset["nproc_per_node"]),
                shm_size=preset["shm_size"],
                zones=list(preset["zones"]),
                max_run_duration=preset["max_run_duration"],
            )
            for name, preset in data["presets"].items()
        }
        return cls(
            project=base["project"],
            image_family=base["image_family"],
            image_project=base["image_project"],
            container_image=base.get("container_image", RUNPOD_IMAGE),
            staging_bucket=base.get("staging_bucket", ""),
            staging_prefix=base.get("staging_prefix", "pgolf/runs"),
            cache_disk_size_gb=int(base["cache_disk_size_gb"]),
            cache_disk_type=base["cache_disk_type"],
            cache_mount_host=base["cache_mount_host"],
            cache_mount_container=base["cache_mount_container"],
            assign_external_ip=bool(base.get("assign_external_ip", True)),
            startup_timeout_seconds=int(base["startup_timeout_seconds"]),
            ssh_timeout_seconds=int(base["ssh_timeout_seconds"]),
            ssh_user=base.get("ssh_user", "pgolf"),
            presets=presets,
        )
