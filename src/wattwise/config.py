"""Central configuration management for WattWise ML.

All file paths are resolved relative to the project root (or via optional
environment variables) so the codebase stays portable across Windows, macOS,
and Linux without hardcoded user directories.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _default_project_root() -> Path:
    """Return the repository root directory (three levels up from config.py)."""
    return Path(__file__).resolve().parents[2]


def _resolve_dir(env_var: str, default_relative: str, project_root: Path) -> Path:
    """Resolve a directory path from an environment variable or project-relative default."""
    raw_value = os.getenv(env_var)
    if not raw_value:
        return (project_root / default_relative).resolve()
    candidate = Path(raw_value).expanduser()
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.resolve()


@dataclass(frozen=True)
class WattWiseConfig:
    """Immutable configuration settings for WattWise ML."""

    project_root: Path
    data_raw_dir: Path
    data_processed_dir: Path
    data_sample_dir: Path
    models_dir: Path
    reports_dir: Path
    figures_dir: Path
    metrics_dir: Path
    logs_dir: Path
    log_level: str
    default_client: str
    forecast_horizon_steps: int
    anomaly_z_threshold: float
    random_seed: int

    def ensure_directories(self) -> None:
        """Create standard working directories if they do not already exist."""
        for directory in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.data_sample_dir,
            self.models_dir,
            self.reports_dir,
            self.figures_dir,
            self.metrics_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def load_config(project_root: Path | None = None, load_env_file: bool = True) -> WattWiseConfig:
    """Load configuration from environment variables and optional .env file.

    Parameters
    ----------
    project_root:
        Explicit project root path. Defaults to the parent of ``src/``.
    load_env_file:
        Whether to read ``<project_root>/.env`` if it exists.
    """
    root = (project_root or _default_project_root()).resolve()
    if load_env_file:
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

    reports_dir = _resolve_dir("WATTWISE_REPORTS_DIR", "reports", root)
    return WattWiseConfig(
        project_root=root,
        data_raw_dir=_resolve_dir("WATTWISE_DATA_RAW_DIR", "data/raw", root),
        data_processed_dir=_resolve_dir("WATTWISE_DATA_PROCESSED_DIR", "data/processed", root),
        data_sample_dir=_resolve_dir("WATTWISE_DATA_SAMPLE_DIR", "data/sample", root),
        models_dir=_resolve_dir("WATTWISE_MODELS_DIR", "models", root),
        reports_dir=reports_dir,
        figures_dir=(reports_dir / "figures").resolve(),
        metrics_dir=(reports_dir / "metrics").resolve(),
        logs_dir=_resolve_dir("WATTWISE_LOGS_DIR", "logs", root),
        log_level=os.getenv("WATTWISE_LOG_LEVEL", "INFO").upper(),
        default_client=os.getenv("WATTWISE_DEFAULT_CLIENT", "MT_309"),
        forecast_horizon_steps=int(os.getenv("WATTWISE_FORECAST_HORIZON_STEPS", "96")),
        anomaly_z_threshold=float(os.getenv("WATTWISE_ANOMALY_Z_THRESHOLD", "3.0")),
        random_seed=int(os.getenv("WATTWISE_RANDOM_SEED", "42")),
    )
