"""Phase 1 smoke tests for package imports, configuration, and logging."""

from __future__ import annotations

from pathlib import Path

from wattwise import __version__
from wattwise.config import WattWiseConfig, load_config
from wattwise.utils.logging_config import setup_logging


def test_package_version_is_defined() -> None:
    """Verify package metadata is importable and non-empty."""
    assert isinstance(__version__, str)
    assert len(__version__) > 0


def test_load_config_resolves_project_paths() -> None:
    """Verify default configuration paths resolve inside the project root."""
    config = load_config(load_env_file=False)
    assert isinstance(config, WattWiseConfig)
    assert config.project_root.name == "wattwise-ml"
    assert config.data_raw_dir == (config.project_root / "data/raw").resolve()
    assert config.models_dir == (config.project_root / "models").resolve()
    assert config.forecast_horizon_steps > 0
    assert config.anomaly_z_threshold > 0


def test_load_config_respects_env_overrides(monkeypatch, tmp_path: Path) -> None:
    """Verify environment variables override default data and model paths."""
    custom_raw = tmp_path / "custom_raw"
    monkeypatch.setenv("WATTWISE_DATA_RAW_DIR", str(custom_raw))
    monkeypatch.setenv("WATTWISE_FORECAST_HORIZON_STEPS", "48")

    config = load_config(load_env_file=False)
    assert config.data_raw_dir == custom_raw.resolve()
    assert config.forecast_horizon_steps == 48


def test_setup_logging_creates_file_handler(tmp_path: Path) -> None:
    """Verify logger initializes cleanly and writes to a configured log file."""
    log_path = tmp_path / "logs" / "smoke.log"
    logger = setup_logging(level="INFO", log_file=log_path, logger_name="wattwise.test_smoke")
    logger.info("Smoke test log entry")

    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    assert log_path.exists()
    assert "Smoke test log entry" in log_path.read_text(encoding="utf-8")
