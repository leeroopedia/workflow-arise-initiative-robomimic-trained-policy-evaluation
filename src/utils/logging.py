"""
Logging configuration for the evaluation pipeline.
"""

import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure structured logging for the evaluation pipeline.

    Args:
        level: Logging level (e.g. ``logging.INFO``, ``logging.DEBUG``).
    """
    fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
    )
