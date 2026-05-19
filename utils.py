"""
Shared utilities: logging, env helpers, rate-limit-aware requests.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
            datefmt="%H:%M:%S",
        ))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------
def env_or_raise(key: str) -> str:
    val = os.getenv(key)
    if not val:
        raise EnvironmentError(f"Missing required environment variable: {key}")
    return val


def env_or_none(key: str) -> Optional[str]:
    return os.getenv(key)


# ---------------------------------------------------------------------------
# Rate-limited HTTP GET with retries
# ---------------------------------------------------------------------------
def safe_get(
    url: str,
    params: Optional[dict] = None,
    headers: Optional[dict] = None,
    max_retries: int = 3,
    backoff: float = 1.0,
    timeout: int = 30,
) -> Optional[requests.Response]:
    """GET with exponential back-off. Returns None on total failure."""
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            if resp.status_code == 429:  # rate-limited
                wait = backoff * (2 ** attempt)
                logging.getLogger("utils").warning(f"Rate-limited, waiting {wait:.1f}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            logging.getLogger("utils").warning(f"Request failed (attempt {attempt+1}): {exc}")
            if attempt < max_retries - 1:
                time.sleep(backoff * (2 ** attempt))
    return None
