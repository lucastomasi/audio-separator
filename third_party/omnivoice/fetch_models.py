"""Download OmniVoice weights for local VoiceStudio. Runs inside .venv-omni.

Only called from "Instalar motor VoiceStudio". Fetches k2-fsa/OmniVoice into
the folder the app passes (Application Support/.../models/omnivoice).
Usage: python fetch_models.py <models_dir>
"""
from __future__ import annotations

import os
import sys

REPO = "k2-fsa/OmniVoice"


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("uso: fetch_models.py <carpeta>", file=sys.stderr)
        return 2
    target = os.path.abspath(argv[1])
    os.makedirs(target, exist_ok=True)
    print(f"Bajando {REPO}…", flush=True)
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=REPO, local_dir=target)
    needed = (
        os.path.join(target, "config.json"),
        os.path.join(target, "audio_tokenizer", "config.json"),
    )
    missing = [path for path in needed if not os.path.isfile(path)]
    weights = any(
        os.path.isfile(os.path.join(target, name))
        for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
    )
    if missing or not weights:
        print("La descarga de OmniVoice quedó incompleta.", file=sys.stderr)
        return 1
    print("ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
