"""Gradio queue settings so light UI never waits behind a CPU job."""
from __future__ import annotations

HEAVY_CONCURRENCY_ID = "heavy"
LIGHT_CONCURRENCY_ID = "light"
DEFAULT_CONCURRENCY = 8

HEAVY = {
    "concurrency_id": HEAVY_CONCURRENCY_ID,
    "concurrency_limit": 1,
}
LIGHT = {
    "queue": False,
    "concurrency_id": LIGHT_CONCURRENCY_ID,
    "show_progress": "hidden",
}
CANCEL = {
    "queue": False,
    "concurrency_id": LIGHT_CONCURRENCY_ID,
    "show_progress": "hidden",
}


def queue_kwargs() -> dict:
    return {
        "default_concurrency_limit": DEFAULT_CONCURRENCY,
    }
