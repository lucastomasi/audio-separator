"""Song generation worker. Runs inside .venv-ace (ACE-Step 1.5, CPU only).

Protocol: one JSON job on stdin. JSON lines on stdout:
  {"progress": 0.4, "desc": "..."}   while working
  {"ok": true, "path": "/abs/file.wav"} or {"ok": false, "error": "..."}  at the end
Everything else (ACE-Step logs, prints) goes to stderr, which the app sends to
a log file. Never downloads: the app checks the weights before starting, and
HF_HUB_OFFLINE stays on.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Real stdout for the protocol. main() swaps sys.stdout for stderr so stray
# prints from ACE-Step can't break the JSON lines.
_PROTO = None

DIT_CONFIG = "acestep-v15-turbo"
MIN_SECONDS = 10.0
MAX_SECONDS = 240.0


def _emit(payload: dict) -> None:
    out = _PROTO or sys.__stdout__
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


def _progress(value, desc=None, **_kwargs):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return
    _emit({"progress": max(0.0, min(1.0, value)), "desc": str(desc or "")[:120]})


def build_params(job: dict):
    from acestep.inference import GenerationConfig, GenerationParams

    caption = str(job.get("caption") or "").strip()
    lyrics = str(job.get("lyrics") or "").strip()
    instrumental = bool(job.get("instrumental"))
    if instrumental or not lyrics:
        lyrics = "[Instrumental]"
        instrumental = True
    duration = float(job.get("duration") or 30.0)
    duration = max(MIN_SECONDS, min(MAX_SECONDS, duration))
    bpm = job.get("bpm")
    try:
        bpm = int(bpm) if bpm else None
    except (TypeError, ValueError):
        bpm = None
    if bpm is not None and not 30 <= bpm <= 300:
        bpm = None
    seed = job.get("seed")
    try:
        seed = int(seed) if seed is not None else -1
    except (TypeError, ValueError):
        seed = -1
    language = str(job.get("vocal_language") or "unknown")

    params = GenerationParams(
        task_type="text2music",
        caption=caption,
        lyrics=lyrics,
        instrumental=instrumental,
        duration=duration,
        bpm=bpm,
        vocal_language=language,
        inference_steps=8,
        seed=seed,
        # DiT-only: no 5Hz language model on CPU.
        thinking=False,
        use_cot_metas=False,
        use_cot_caption=False,
        use_cot_language=False,
    )
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=seed < 0,
        seeds=None if seed < 0 else [seed],
        audio_format="wav",
    )
    return params, config


def _patch_for_torch_22() -> None:
    """torch 2.2.2 (last Intel Mac wheel) can't build weight_norm layers on the
    meta device that diffusers uses for low-memory loading. Load the VAE the
    plain way instead; it is small (~170M params)."""
    from diffusers.models import AutoencoderOobleck

    original = AutoencoderOobleck.from_pretrained.__func__

    def from_pretrained(cls, *args, **kwargs):
        kwargs.setdefault("low_cpu_mem_usage", False)
        return original(cls, *args, **kwargs)

    AutoencoderOobleck.from_pretrained = classmethod(from_pretrained)


def run(job: dict) -> dict:
    checkpoints = os.path.abspath(str(job["checkpoints"]))
    out_dir = os.path.abspath(str(job["out_dir"]))
    os.makedirs(out_dir, exist_ok=True)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = checkpoints

    _progress(0.02, "Cargando el generador…")
    import torch

    threads = int(job.get("threads") or 0)
    if threads > 0:
        torch.set_num_threads(threads)

    _patch_for_torch_22()
    from acestep.handler import AceStepHandler
    from acestep.inference import generate_music

    handler = AceStepHandler()
    # The app already checked the weights. Skip ACE-Step's own check, which
    # also wants the 1.7B LM and would try to download it.
    handler._ensure_models_present = lambda **_kwargs: None
    status, ok = handler.initialize_service(
        project_root="",
        config_path=DIT_CONFIG,
        device="cpu",
        use_flash_attention=False,
        compile_model=False,
        offload_to_cpu=False,
        offload_dit_to_cpu=False,
        quantization=None,
        use_mlx_dit=False,
    )
    if not ok:
        return {"ok": False, "error": "No se pudo cargar el generador.", "detail": str(status)[-800:]}

    params, config = build_params(job)
    _progress(0.1, "Generando…")
    result = generate_music(handler, None, params, config, save_dir=out_dir, progress=_progress)
    if not result.success:
        return {"ok": False, "error": "El generador no produjo audio.", "detail": str(result.error)[-800:]}
    for audio in result.audios:
        path = audio.get("path") or ""
        if path and os.path.isfile(path):
            return {"ok": True, "path": os.path.abspath(path)}
    return {"ok": False, "error": "El generador no produjo audio."}


def main() -> int:
    global _PROTO
    _PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr
    raw = sys.stdin.readline()
    try:
        job = json.loads(raw)
    except json.JSONDecodeError:
        _emit({"ok": False, "error": "Pedido inválido."})
        return 2
    try:
        reply = run(job)
    except Exception as exc:  # noqa: BLE001 - reported to the app, details in the log
        import traceback

        traceback.print_exc()
        reply = {"ok": False, "error": "El generador falló.", "detail": str(exc)[-800:]}
    if reply.get("detail"):
        print("detail:", reply["detail"], file=sys.stderr)
    _emit(reply)
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
