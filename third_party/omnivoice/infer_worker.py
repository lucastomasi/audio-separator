"""OmniVoice worker. Runs inside .venv-omni. Do not import from the app venv.

Protocol: one JSON job on stdin. JSON lines on stdout:
  {"progress": 0.4, "desc": "..."}
  {"ok": true, "path": "/abs/file.wav"} or {"ok": false, "error": "..."}
Never downloads: the app checks the weights first and HF_HUB_OFFLINE stays on.
"""
from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_HUB_KERNELS", "0")

_PROTO = None
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _emit(payload: dict) -> None:
    out = _PROTO or sys.__stdout__
    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    out.flush()


def _progress(value, desc=None) -> None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return
    _emit({"progress": max(0.0, min(1.0, value)), "desc": str(desc or "")[:120]})


def _save_wav(path: str, audio, sample_rate: int) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if isinstance(audio, torch.Tensor):
        data = audio.detach().cpu().float().numpy()
    else:
        data = np.asarray(audio, dtype=np.float32)
    if data.ndim == 2:
        data = data[0] if data.shape[0] <= 8 else data[:, 0]
    sf.write(path, data, int(sample_rate))


def run(job: dict) -> dict:
    text = str(job.get("text") or "").strip()
    dest = os.path.abspath(str(job.get("dest") or ""))
    model_dir = os.path.abspath(str(job.get("model_dir") or ""))
    if not text:
        return {"ok": False, "error": "Escribí un texto."}
    if not dest:
        return {"ok": False, "error": "Falta el archivo de salida."}
    if not model_dir or not os.path.isdir(model_dir):
        return {"ok": False, "error": "Faltan los pesos de OmniVoice."}

    _progress(0.05, "Cargando VoiceStudio…")
    import torch
    from omnivoice.models.omnivoice import OmniVoice
    from omnivoice.utils.dtype import tts_dtype_name

    threads = int(job.get("threads") or 0)
    if threads > 0:
        torch.set_num_threads(threads)

    device = "cpu"
    model = OmniVoice.from_pretrained(
        model_dir,
        device_map=device,
        dtype=getattr(torch, tts_dtype_name(device)),
        load_asr=False,
        allow_tokenizer_fallback=False,
    )
    _progress(0.35, "Generando voz…")
    kwargs = {
        "text": text,
        "language": job.get("language") or "es",
    }
    ref_audio = job.get("ref_audio") or ""
    ref_text = job.get("ref_text") or ""
    instruct = job.get("instruct") or ""
    if ref_audio:
        if not os.path.isfile(ref_audio):
            return {"ok": False, "error": "Falta el audio de referencia para clonar."}
        kwargs["ref_audio"] = ref_audio
        if ref_text:
            kwargs["ref_text"] = ref_text
        else:
            return {
                "ok": False,
                "error": "Para clonar hace falta la transcripción de la referencia. Instalá el transcriptor o usá una frase ya transcripta.",
            }
    elif instruct:
        kwargs["instruct"] = instruct
    audios = model.generate(**kwargs)
    if not audios:
        return {"ok": False, "error": "VoiceStudio no produjo audio."}
    _save_wav(dest, audios[0], int(getattr(model, "sampling_rate", 24000) or 24000))
    if not os.path.isfile(dest) or os.path.getsize(dest) < 44:
        return {"ok": False, "error": "VoiceStudio no produjo audio."}
    _progress(1.0, "Listo")
    return {"ok": True, "path": dest}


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
    except Exception as exc:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        reply = {"ok": False, "error": "VoiceStudio falló.", "detail": str(exc)[-800:]}
    if reply.get("detail"):
        print("detail:", reply["detail"], file=sys.stderr)
    _emit(reply)
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
