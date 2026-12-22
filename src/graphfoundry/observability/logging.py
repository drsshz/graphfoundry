"""Application logging configured explicitly at process startup."""

import sys

from loguru import logger

from graphfoundry.config import Settings


def configure_logging(settings: Settings) -> None:
    """Replace application log sinks with one environment-configured stdout sink."""
    logger.remove()
    logger.configure(extra={"service": "graphfoundry", "environment": settings.environment})
    logger.add(
        sys.stdout,
        level=settings.log_level,
        serialize=settings.log_format == "json",
        colorize=False,
        backtrace=False,
        diagnose=False,
        enqueue=False,
    )
