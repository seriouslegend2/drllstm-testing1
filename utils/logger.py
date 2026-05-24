"""Centralised logging utilities.

The legacy code called ``log(msg)`` as a thin wrapper around ``print``. That
flooded stdout (millions of lines for a 4990-task run). This module keeps the
``log()`` helper for backward compatibility but routes it through the stdlib
``logging`` package so verbosity is controllable from the CLI.

Usage::

    from utils.logger import log, configure
    configure(level="INFO", log_file="runs/<ts>/run.log")
    log("hello")
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_LOGGER_NAME = "drllstm"
_logger = logging.getLogger(_LOGGER_NAME)
_logger.setLevel(logging.WARNING)
_logger.propagate = False


def configure(level: str = "WARNING", log_file: Optional[str] = None) -> None:
    """Configure the package logger. Safe to call multiple times."""
    numeric_level = getattr(logging, level.upper(), logging.WARNING)
    _logger.setLevel(numeric_level)

    # Drop any previous handlers so re-configuration is idempotent.
    for handler in list(_logger.handlers):
        _logger.removeHandler(handler)

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    _logger.addHandler(stream)

    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="w")
        file_handler.setFormatter(fmt)
        _logger.addHandler(file_handler)


def log(message: str) -> None:
    """Backward-compatible entry point used across the codebase."""
    _logger.info(message)


def get_logger() -> logging.Logger:
    return _logger
