"""Logging configuration utilities for WattWise ML."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    logger_name: str = "wattwise",
) -> logging.Logger:
    """Configure and return a structured logger without duplicating handlers.

    Parameters
    ----------
    level:
        Standard Python logging level name (e.g., ``"INFO"``, ``"DEBUG"``).
    log_file:
        Optional path to a log file. Parent directories are created automatically.
    logger_name:
        Logger namespace. Defaults to ``"wattwise"``.
    """
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if not logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        resolved_path = log_file.resolve()
        has_file_handler = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == resolved_path
            for handler in logger.handlers
        )
        if not has_file_handler:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(resolved_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger
