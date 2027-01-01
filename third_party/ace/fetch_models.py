"""Download ACE-Step 1.5 weights for CPU generation. Runs inside .venv-ace.

Only called from "Instalar generador". Fetches the turbo DiT, the VAE and the
text encoder; skips the 1.7B language model (not used on CPU).
Usage: python fetch_models.py <checkpoints_dir>
"""
from __future__ import annotations

import sys

REPO = "ACE-Step/Ace-Step1.5"
COMPONENTS = ("acestep-v15-turbo", "vae", "Qwen3-Embedding-0.6B")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("uso: fetch_models.py <carpeta>", file=sys.stderr)
        return 2
    from huggingface_hub import snapshot_download

    target = argv[1]
    for name in COMPONENTS:
        print(f"Bajando {name}…", flush=True)
        snapshot_download(
            repo_id=REPO,
            local_dir=target,
            allow_patterns=[f"{name}/*"],
        )
    print("ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
