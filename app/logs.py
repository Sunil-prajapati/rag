"""Logging: one line for each thing worth knowing when something goes wrong.

The API turns it on. Set LOG_LEVEL=DEBUG in .env to also log question text.
"""

import logging

from app.config import LOG_LEVEL

log = logging.getLogger("rag")
log.addHandler(logging.NullHandler())  # stay silent until setup() is called


def setup() -> None:
    if any(isinstance(h, logging.StreamHandler) for h in log.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)
    log.setLevel(LOG_LEVEL)
    log.propagate = False
    # Docker calls /health every few seconds; leave that out of the web log
    logging.getLogger("uvicorn.access").addFilter(
        lambda record: "/health" not in record.getMessage()
    )
