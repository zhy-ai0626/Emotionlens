"""Project logger. Use `from backend.log import log` instead of print().

Messages go to stderr with a timestamp; set EMO_LOG_LEVEL=DEBUG for more.
Works both under `python main.py` and plain `uvicorn backend.server:app`.
"""
import logging
import os

log = logging.getLogger("emotionlens")

if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s [%(module)s] %(message)s",
                                      datefmt="%H:%M:%S"))
    log.addHandler(_h)
    log.setLevel(os.getenv("EMO_LOG_LEVEL", "INFO").upper())
    log.propagate = False
