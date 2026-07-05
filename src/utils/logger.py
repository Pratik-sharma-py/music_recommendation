"""
logger.py
================================================================
Structured logging setup, replacing the print() statements used
throughout Chapters 1-14. print() disappears the moment a notebook
closes; a log FILE survives, can be searched, filtered by severity,
and is what a real production system relies on to debug issues
after the fact -- nobody re-runs a live notebook to find out why
a recommendation service failed at 3am.
================================================================
"""

import logging
from pathlib import Path


def get_logger(name, log_file="logs/recommender.log", level="INFO"):
    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers if called multiple times
        return logger

    logger.setLevel(getattr(logging, level))

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Console handler -- for interactive/notebook use
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler -- for persistent, searchable production logs
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# Usage, replacing this Chapter 12 pattern:
#   print("Engine loaded:", rec.X.shape[0], "tracks")
#
# with:
#   from logger import get_logger
#   logger = get_logger(__name__)
#   logger.info(f"Engine loaded: {rec.X.shape[0]} tracks")
#
# The difference matters at 3am when something breaks in production:
# logger.error(f"No track found matching '{track_name}'") leaves a permanent,
# timestamped, searchable record. A print() statement is already gone.