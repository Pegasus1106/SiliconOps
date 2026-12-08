"""Process settings (environment) and typed server configuration (config/siliconops.yaml)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    root: Path
    var: Path
    database_url: str
    temporal_address: str
    temporal_namespace: str
    task_queue: str
    config_path: Path


@lru_cache
def settings() -> Settings:
    var = Path(os.environ.get("SILICONOPS_VAR", ROOT / "var"))
    return Settings(
        root=ROOT,
        var=var,
        database_url=os.environ.get("SILICONOPS_DATABASE_URL", "postgresql+psycopg://siliconops:siliconops-dev@127.0.0.1:55432/siliconops"),
        temporal_address=os.environ.get("SILICONOPS_TEMPORAL_ADDRESS", "127.0.0.1:7233"),
        temporal_namespace=os.environ.get("SILICONOPS_TEMPORAL_NAMESPACE", "siliconops"),
        task_queue=os.environ.get("SILICONOPS_TASK_QUEUE", "siliconops-investigations"),
        config_path=Path(os.environ.get("SILICONOPS_CONFIG", ROOT / "config" / "siliconops.yaml")),
    )


# ----------------------------------------------------------------------------- typed config
class ParamSpec(BaseModel):
    type: Literal["int"]
    min: int
    max: int
    default: int
    flag: str


class ProfileConfig(BaseModel):
    description: str
    argv: list[str]
    params: dict[str, ParamSpec] = Field(default_factory=dict)
    timeout_s: int
    output_limit_kb: int = 256


class Mount(BaseModel):
    source: str
    target: str


class RunnerConfig(BaseModel):
    backend: Literal["docker", "local"] = "docker"
    image: str
    cpus: float = 2
    memory_mb: int = 3072
    pids_limit: int = 256
    max_concurrent_jobs: int = 1      # >1 makes concurrent jobs share CPUs and skews throughput comparisons
    mounts: list[Mount] = Field(default_factory=list)


class Tolerance(BaseModel):
    atol: float
    rtol: float


class VerificationConfig(BaseModel):
    throughput_min_ratio: float = 0.9


class ProjectConfig(BaseModel):
    display_name: str
    repo: str
    allowed_refs: list[str]
    docs: list[str] = Field(default_factory=list)
    runner: RunnerConfig
    correctness: Tolerance
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    profiles: dict[str, ProfileConfig]


class InvestigationBudget(BaseModel):
    max_model_calls: int = 24
    max_tool_calls: int = 30
    max_compute_seconds: int = 1200
    max_model_cost_usd: float = 0.60
    max_patch_proposals: int = 2


class BudgetConfig(BaseModel):
    global_usd_cap: float
    default_investigation: InvestigationBudget


class ModelConfig(BaseModel):
    provider: Literal["bedrock", "scripted"] = "bedrock"
    model_id: str = ""
    region: str = "us-east-1"
    max_output_tokens: int = 1200
    temperature: float = 0.2
    pricing_file: str = "config/pricing.yaml"


class AgentConfig(BaseModel):
    max_turns: int = 20
    approval_timeout_s: int = 86400
    context_char_budget: int = 60000
    require_distinct_approver: bool = False   # four-eyes rule: requester may not approve their own patch


class AppConfig(BaseModel):
    projects: dict[str, ProjectConfig]
    budgets: BudgetConfig
    model: ModelConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)

    def project(self, project_id: str) -> ProjectConfig:
        if project_id not in self.projects:
            raise KeyError(f"unknown project {project_id!r}")
        return self.projects[project_id]


@lru_cache
def app_config() -> AppConfig:
    raw = yaml.safe_load(settings().config_path.read_text())
    cfg = AppConfig.model_validate(raw)
    # environment overrides for the model, so account-specific choices stay out of git
    if os.environ.get("SILICONOPS_MODEL_ID"):
        cfg.model.model_id = os.environ["SILICONOPS_MODEL_ID"]
    if os.environ.get("SILICONOPS_MODEL_PROVIDER"):
        cfg.model.provider = os.environ["SILICONOPS_MODEL_PROVIDER"]  # type: ignore[assignment]
    if os.environ.get("SILICONOPS_BEDROCK_REGION"):
        cfg.model.region = os.environ["SILICONOPS_BEDROCK_REGION"]
    return cfg


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else settings().root / p
