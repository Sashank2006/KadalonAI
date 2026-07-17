"""Project-wide logger factory.

A thin wrapper around ``logging.getLogger`` that guarantees every logger
emits to stderr and respects ``LOG_LEVEL`` from the environment.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_DEFAULT_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
_DEFAULT_FORMAT = "[%(asctime)s] %(levelname)s %(name)s: %(message)s"


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a configured logger.

    Args:
        name: Logger name; typically the calling module's ``__name__``.

    Returns:
        A ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name if name else "kadalonai")

    if not logger.handlers:
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(_DEFAULT_LEVEL)
        logger.propagate = False

    return logger
