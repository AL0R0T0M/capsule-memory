"""structlog configuration."""

from __future__ import annotations

import logging as stdlib_logging
import sys
from typing import cast

import structlog
from structlog.stdlib import BoundLogger
from structlog.types import Processor


def configure_logging(*, level: str = "INFO", json: bool = False) -> None:
    """Configure stdlib logging + structlog. Console renderer by default, JSON on demand."""
    numeric_level = getattr(stdlib_logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = stdlib_logging.INFO
    stdlib_logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=numeric_level,
        force=True,
    )
    processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
    ]
    if json:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer(colors=False))
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> BoundLogger:
    """Return a bound structlog logger."""
    return cast(BoundLogger, structlog.get_logger(name))
