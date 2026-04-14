"""
logger_setup.py — Centralized logging configuration for Playlist Chaos AI.

Writes structured log lines to both the console and logs/app.log.
Import and call setup_logging() once at app startup.

Log levels used across the project:
  INFO  — normal AI call inputs/outputs, retrieval results, guardrail passes
  WARNING — guardrail blocks, degraded-mode fallbacks
  ERROR — API failures, JSON parse errors
  DEBUG — per-embedding cache hits (verbose; only visible when level=DEBUG)
"""

import logging
import os
from pathlib import Path


def setup_logging(log_dir: str = "logs", level: int = logging.INFO) -> None:
    """
    Configure root logger with a file handler and a console handler.
    Safe to call multiple times — handlers are only added once.
    """
    root = logging.getLogger()
    if root.handlers:
        return  # Already configured; don't add duplicate handlers.

    root.setLevel(level)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler — persists across sessions.
    Path(log_dir).mkdir(exist_ok=True)
    file_handler = logging.FileHandler(
        Path(log_dir) / "app.log", encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    # Console handler — useful during development and debugging.
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    logging.getLogger(__name__).info("Logging initialized → %s/app.log", log_dir)
