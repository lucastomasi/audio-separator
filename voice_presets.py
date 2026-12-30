"""Conversion presets and per-model saved knobs. JSON next to the voice."""
from __future__ import annotations

import json
import os

PRESETS = {
    "natural": {
        "index_rate": 0.55,
        "protect": 0.40,
        "rms_mix_rate": 0.35,
        "f0_method": "hybrid",
        "filter_radius": 3,
        "post_process": True,
        "keep_unvoiced": True,
        "deess": 0.30,
    },
    "fiel": {
        "index_rate": 0.78,
        "protect": 0.33,
        "rms_mix_rate": 0.25,
        "f0_method": "rmvpe",
        "filter_radius": 0,
        "post_process": True,
        "keep_unvoiced": True,
        "deess": 0.25,
    },
    "creativo": {
        "index_rate": 0.90,
        "protect": 0.22,
        "rms_mix_rate": 0.15,
        "f0_method": "fcpe",
        "filter_radius": 0,
        "post_process": False,
        "keep_unvoiced": False,
        "deess": 0.15,
    },
}

PRESET_LABELS = {
    "natural": "Natural",
    "fiel": "Fiel",
    "creativo": "Creativo",
}

DEFAULT_PRESET = "fiel"


def preset_values(name: str | None) -> dict:
    key = (name or DEFAULT_PRESET).strip().lower()
    aliases = {
        "natural": "natural",
        "fiel": "fiel",
        "creativo": "creativo",
        "Natural": "natural",
        "Fiel": "fiel",
        "Creativo": "creativo",
    }
    key = aliases.get(name or "", key)
    return dict(PRESETS.get(key) or PRESETS[DEFAULT_PRESET])


def preset_path(model_path: str) -> str:
    folder = os.path.dirname(os.path.abspath(model_path))
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(folder, f"{stem}.preset.json")


def load_model_preset(model_path: str) -> dict | None:
    if not model_path:
        return None
    path = preset_path(model_path)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def save_model_preset(model_path: str, values: dict) -> str:
    if not model_path or not os.path.isfile(model_path):
        raise ValueError("Elegí un modelo para guardar el preset.")
    path = preset_path(model_path)
    payload = dict(values or {})
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path


def merge_preset(base: dict | None, override: dict | None) -> dict:
    merged = dict(base or preset_values(DEFAULT_PRESET))
    for key, value in (override or {}).items():
        if value is not None:
            merged[key] = value
    return merged
