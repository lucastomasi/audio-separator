"""Local cloned TTS on onnxruntime. No torch, no mid-job download."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

CHATTERBOX_REPO = "onnx-community/chatterbox-multilingual-ONNX"
CHATTERBOX_DIRNAME = "chatterbox-multilingual-q4"
PIPER_DIRNAME = "piper"
PIPER_VOICE = "es_AR-daniela-high"
PIPER_HF_PREFIX = "es/es_AR/daniela/high"
S3GEN_SR = 24000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562
SUPPORTED_LANGS = ("es", "en", "pt", "fr", "it")
MISSING_TTS = (
    "Faltan pesos de TTS. En Ajustes pulsá Instalar voces TTS "
    "(Chatterbox ONNX q4 y/o Piper es_AR)."
)

CHATTERBOX_FILES = (
    "onnx/speech_encoder.onnx",
    "onnx/speech_encoder.onnx_data",
    "onnx/embed_tokens.onnx",
    "onnx/embed_tokens.onnx_data",
    "onnx/conditional_decoder.onnx",
    "onnx/conditional_decoder.onnx_data",
    "onnx/language_model_q4.onnx",
    "onnx/language_model_q4.onnx_data",
    "tokenizer.json",
)
PIPER_FILES = (
    f"{PIPER_HF_PREFIX}/{PIPER_VOICE}.onnx",
    f"{PIPER_HF_PREFIX}/{PIPER_VOICE}.onnx.json",
)

_ES_G2P = {
    "a": "a",
    "e": "e",
    "i": "i",
    "o": "o",
    "u": "u",
    "á": "a",
    "é": "e",
    "í": "i",
    "ó": "o",
    "ú": "u",
    "ü": "u",
    "b": "b",
    "v": "b",
    "c": "k",
    "d": "d",
    "f": "f",
    "g": "ɡ",
    "h": "",
    "j": "χ",
    "k": "k",
    "l": "l",
    "m": "m",
    "n": "n",
    "ñ": "ɲ",
    "p": "p",
    "q": "k",
    "r": "ɾ",
    "s": "s",
    "t": "t",
    "w": "w",
    "x": "s",
    "y": "ʝ",
    "z": "s",
    " ": " ",
    ",": ",",
    ".": ".",
    "?": "?",
    "!": "!",
    "-": "-",
}


def tts_root() -> Path:
    from app_env import data_dir

    path = Path(data_dir()) / "library" / "models" / "tts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def chatterbox_dir() -> Path:
    return tts_root() / CHATTERBOX_DIRNAME


def piper_dir() -> Path:
    return tts_root() / PIPER_DIRNAME


def _file_ok(path: Path, min_size: int = 16) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_size
    except OSError:
        return False


def chatterbox_ready() -> bool:
    root = chatterbox_dir()
    needed = (
        root / "speech_encoder.onnx",
        root / "embed_tokens.onnx",
        root / "conditional_decoder.onnx",
        root / "language_model_q4.onnx",
        root / "tokenizer.json",
    )
    return all(_file_ok(path) for path in needed)


def piper_ready() -> bool:
    root = piper_dir()
    return _file_ok(root / f"{PIPER_VOICE}.onnx") and _file_ok(
        root / f"{PIPER_VOICE}.onnx.json"
    )


def missing_tts_assets() -> list[str]:
    missing = []
    if not chatterbox_ready():
        missing.append("Chatterbox ONNX q4")
    if not piper_ready():
        missing.append("Piper es_AR daniela")
    return missing


def tts_status_line() -> str:
    missing = missing_tts_assets()
    if not missing:
        return (
            "TTS local listo (Chatterbox q4, uso comercial MIT). "
            "Piper es_AR daniela queda como respaldo de **solo uso personal**."
        )
    return (
        "Faltan voces TTS: "
        + ", ".join(missing)
        + ". Chatterbox es el motor comercial. "
        "Piper es_AR daniela es solo uso personal. "
        "Instalalas acá; no se bajan a mitad del trabajo."
    )


def _hf_token() -> str | None:
    try:
        from gpu_secrets import get as secret

        token = secret("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    return os.environ.get("HF_TOKEN") or None


def _download_file(url: str, dest: Path, token: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "AudioSeparator"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response, open(tmp, "wb") as handle:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            handle.write(chunk)
    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Descarga vacía: {dest.name}")
    tmp.replace(dest)


def _hf_url(repo: str, filename: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{filename}"


def install_tts_assets(log=None) -> list[str]:
    """Download missing Chatterbox q4 and Piper weights into data_dir."""

    def _log(msg: str):
        if log:
            log(msg)

    written: list[str] = []
    token = _hf_token()
    dest = chatterbox_dir()
    dest.mkdir(parents=True, exist_ok=True)
    if chatterbox_ready():
        _log("OK Chatterbox ONNX q4")
    else:
        for repo_file in CHATTERBOX_FILES:
            local = dest / Path(repo_file).name
            if _file_ok(local):
                continue
            _log(f"Descargando {local.name}…")
            _download_file(_hf_url(CHATTERBOX_REPO, repo_file), local, token=token)
            written.append(local.name)
        if not chatterbox_ready():
            raise RuntimeError("Chatterbox ONNX q4 incompleto.")
        _log("Listo Chatterbox ONNX q4")

    pdir = piper_dir()
    pdir.mkdir(parents=True, exist_ok=True)
    if piper_ready():
        _log("OK Piper es_AR")
    else:
        for repo_file in PIPER_FILES:
            local = pdir / Path(repo_file).name
            if _file_ok(local):
                continue
            _log(f"Descargando {local.name}…")
            _download_file(
                _hf_url("rhasspy/piper-voices", repo_file), local, token=token
            )
            written.append(local.name)
        if not piper_ready():
            raise RuntimeError("Piper es_AR incompleto.")
        _log("Listo Piper es_AR")
    return written


def _session(path: Path):
    import onnxruntime

    opts = onnxruntime.SessionOptions()
    opts.intra_op_num_threads = 2
    return onnxruntime.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


class _JsonBpe:
    """Minimal tokenizer.json BPE so the app venv does not need transformers."""

    def __init__(self, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = data.get("model") or {}
        self.vocab = dict(model.get("vocab") or {})
        merges = model.get("merges") or []
        self.ranks = {}
        for index, merge in enumerate(merges):
            if isinstance(merge, str):
                left, _, right = merge.partition(" ")
                self.ranks[(left, right)] = index
            elif isinstance(merge, (list, tuple)) and len(merge) == 2:
                self.ranks[(str(merge[0]), str(merge[1]))] = index
        self.unk = self.vocab.get("<unk>", self.vocab.get("[UNK]", 0))
        added = data.get("added_tokens") or []
        for item in added:
            token = item.get("content") if isinstance(item, dict) else None
            idx = item.get("id") if isinstance(item, dict) else None
            if token is not None and idx is not None:
                self.vocab[str(token)] = int(idx)

    def encode(self, text: str) -> list[int]:
        pieces = []
        buf = text or ""
        specials = sorted(
            (tok for tok in self.vocab if tok.startswith("[") and tok.endswith("]")),
            key=len,
            reverse=True,
        )
        while buf:
            hit = None
            for tok in specials:
                if buf.startswith(tok):
                    hit = tok
                    break
            if hit:
                pieces.append(hit)
                buf = buf[len(hit) :]
                continue
            pieces.append(buf[0])
            buf = buf[1:]
        ids = []
        for piece in pieces:
            if piece in self.vocab:
                ids.append(int(self.vocab[piece]))
                continue
            ids.extend(self._bpe(piece))
        return ids or [int(self.unk)]

    def _bpe(self, token: str) -> list[int]:
        symbols = list(token)
        if not symbols:
            return []
        while len(symbols) > 1:
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)]
            ranked = [(self.ranks[pair], pair) for pair in pairs if pair in self.ranks]
            if not ranked:
                break
            _, best = min(ranked)
            merged = []
            i = 0
            while i < len(symbols):
                if (
                    i < len(symbols) - 1
                    and symbols[i] == best[0]
                    and symbols[i + 1] == best[1]
                ):
                    merged.append(best[0] + best[1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        out = []
        for symbol in symbols:
            out.append(int(self.vocab.get(symbol, self.unk)))
        return out


def _load_ref_audio(path: str, sr: int = S3GEN_SR):
    import numpy as np

    import audio_io

    wave, _ = audio_io.load(path, mono=True, sr=sr)
    wave = np.asarray(wave, dtype=np.float32)
    if wave.ndim > 1:
        wave = wave.mean(axis=0)
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > 1:
        wave = wave / peak
    return wave[np.newaxis, :]


def _write_wav(path: str, wave, sr: int) -> str:
    import numpy as np
    import soundfile as sf

    audio = np.asarray(wave, dtype=np.float32).squeeze()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    sf.write(path, audio, int(sr))
    return os.path.abspath(path)


def synthesize_chatterbox(
    text: str,
    ref_audio_path: str,
    language: str = "es",
    exaggeration: float = 0.5,
    out_path: str | None = None,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """Zero-shot clone with local Chatterbox ONNX q4."""
    import numpy as np

    text = (text or "").strip()
    if not text:
        raise ValueError("Falta el texto a sintetizar.")
    if not ref_audio_path or not os.path.isfile(ref_audio_path):
        raise ValueError("Falta el audio de referencia para clonar la voz.")
    lang = (language or "es").lower()
    if lang not in SUPPORTED_LANGS:
        raise ValueError("Idioma no soportado.")
    if not chatterbox_ready():
        remote = _try_remote_chatterbox(text, ref_audio_path, lang, exaggeration, out_path)
        if remote:
            return remote
        raise ValueError(MISSING_TTS)

    root = chatterbox_dir()
    encoder = _session(root / "speech_encoder.onnx")
    embed = _session(root / "embed_tokens.onnx")
    lm = _session(root / "language_model_q4.onnx")
    decoder = _session(root / "conditional_decoder.onnx")
    tokenizer = _JsonBpe(root / "tokenizer.json")

    prompt = f"[{lang}]{text}"
    input_ids = np.asarray([tokenizer.encode(prompt)], dtype=np.int64)
    position_ids = np.where(
        input_ids >= START_SPEECH_TOKEN,
        0,
        np.arange(input_ids.shape[1])[np.newaxis, :] - 1,
    ).astype(np.int64)
    audio_values = _load_ref_audio(ref_audio_path)
    exaggeration_arr = np.array([float(exaggeration)], dtype=np.float32)

    generate_tokens = np.array([[START_SPEECH_TOKEN]], dtype=np.int64)
    past = None
    attention_mask = None
    prompt_token = None
    ref_x_vector = None
    prompt_feat = None
    batch_size = 1
    for step in range(int(max_new_tokens)):
        inputs_embeds = embed.run(
            None,
            {
                "input_ids": input_ids if step == 0 else generate_tokens[:, -1:],
                "position_ids": position_ids
                if step == 0
                else np.full((1, 1), step + 1, dtype=np.int64),
                "exaggeration": exaggeration_arr,
            },
        )[0]
        if step == 0:
            cond_emb, prompt_token, ref_x_vector, prompt_feat = encoder.run(
                None, {"audio_values": audio_values}
            )
            inputs_embeds = np.concatenate((cond_emb, inputs_embeds), axis=1)
            batch_size, seq_len, _ = inputs_embeds.shape
            past = _empty_past(lm, batch_size)
            attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
        feeds = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
        }
        feeds.update(past)
        outputs = lm.run(None, feeds)
        logits = outputs[0][:, -1, :]
        next_token = _sample_token(logits, temperature=temperature, top_p=top_p)
        generate_tokens = np.concatenate((generate_tokens, next_token), axis=-1)
        if int(next_token.flatten()[0]) == STOP_SPEECH_TOKEN:
            break
        attention_mask = np.concatenate(
            [attention_mask, np.ones((batch_size, 1), dtype=np.int64)], axis=1
        )
        past = _present_to_past(lm, outputs[1:])

    speech_tokens = generate_tokens[:, 1:-1]
    if prompt_token is not None:
        speech_tokens = np.concatenate([prompt_token, speech_tokens], axis=1)
    wav = decoder.run(
        None,
        {
            "speech_tokens": speech_tokens,
            "speaker_embeddings": ref_x_vector,
            "speaker_features": prompt_feat,
        },
    )[0]
    dest = out_path or os.path.join(str(tts_root()), "chatterbox_out.wav")
    return _write_wav(dest, wav, S3GEN_SR)


def _sample_token(logits, temperature: float = 0.7, top_p: float = 0.9):
    """Nucleus sampling. temperature<=0 falls back to greedy (tests / deterministic)."""
    import numpy as np

    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[np.newaxis, :]
    temp = float(temperature or 0.0)
    if temp <= 1e-5:
        token = np.argmax(scores, axis=-1, keepdims=True)
        return token.astype(np.int64)
    scaled = scores / temp
    scaled = scaled - np.max(scaled, axis=-1, keepdims=True)
    probs = np.exp(scaled)
    probs = probs / np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
    p = float(top_p or 1.0)
    if 0.0 < p < 1.0:
        order = np.argsort(probs[0])[::-1]
        cumulative = np.cumsum(probs[0, order])
        cutoff = int(np.searchsorted(cumulative, p, side="left"))
        keep = order[: max(1, cutoff + 1)]
        mask = np.zeros_like(probs[0])
        mask[keep] = probs[0, keep]
        total = float(mask.sum())
        if total > 0:
            probs = (mask / total)[np.newaxis, :]
    token = np.array([[int(np.random.choice(probs.shape[-1], p=probs[0]))]], dtype=np.int64)
    return token


def _empty_past(session, batch_size: int) -> dict:
    import numpy as np

    past = {}
    for item in session.get_inputs():
        name = item.name
        if not name.startswith("past_key_values"):
            continue
        shape = []
        for dim in item.shape:
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            else:
                shape.append(0)
        if len(shape) == 4:
            shape[0] = batch_size
            shape[2] = 0
        past[name] = np.zeros(shape, dtype=np.float32)
    if past:
        return past
    # Fallback matching the published Chatterbox multilingual card.
    for layer in range(30):
        for kv in ("key", "value"):
            past[f"past_key_values.{layer}.{kv}"] = np.zeros(
                [batch_size, 16, 0, 64], dtype=np.float32
            )
    return past


def _present_to_past(session, presents) -> dict:
    past = {}
    inputs = [item.name for item in session.get_inputs() if item.name.startswith("past_")]
    if inputs and len(inputs) == len(presents):
        for name, value in zip(inputs, presents):
            past[name] = value
        return past
    idx = 0
    for layer in range(30):
        for kv in ("key", "value"):
            if idx < len(presents):
                past[f"past_key_values.{layer}.{kv}"] = presents[idx]
                idx += 1
    return past


def _try_remote_chatterbox(text, ref_audio_path, language, exaggeration, out_path):
    """Optional Hugging Face Space when local weights are missing and HF_TOKEN is set."""
    token = _hf_token()
    if not token:
        return None
    dest = out_path or os.path.join(str(tts_root()), "chatterbox_remote.wav")
    try:
        payload = json.dumps(
            {
                "data": [text, language, float(exaggeration)],
            }
        ).encode("utf-8")
        url = (
            "https://resembleai-chatterbox-multilingual-tts.hf.space/api/predict"
        )
        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "User-Agent": "AudioSeparator",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
        if body[:4] == b"RIFF":
            Path(dest).write_bytes(body)
            return os.path.abspath(dest)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def _spanish_phonemes(text: str) -> list[str]:
    raw = (text or "").strip().lower()
    out = []
    i = 0
    while i < len(raw):
        pair = raw[i : i + 2]
        if pair in {"ch", "ll", "rr", "qu"}:
            mapped = {"ch": "ʃ", "ll": "ʝ", "rr": "r", "qu": "k"}[pair]
            out.append(mapped)
            i += 2
            continue
        char = raw[i]
        mapped = _ES_G2P.get(char)
        if mapped is None:
            if char.isdigit():
                out.append(char)
        elif mapped:
            out.append(mapped)
        i += 1
    return out or ["a"]


def _piper_ids(config: dict, phonemes: list[str]) -> list[int]:
    id_map = config.get("phoneme_id_map") or {}
    bos = (id_map.get("^") or [1])[0]
    eos = (id_map.get("$") or [2])[0]
    pad = (id_map.get("_") or [0])[0]
    ids = [int(bos)]
    for phoneme in phonemes:
        values = id_map.get(phoneme)
        if not values:
            continue
        ids.extend(int(v) for v in values)
        ids.append(int(pad))
    ids.append(int(eos))
    return ids


def synthesize_piper(
    text: str,
    language: str = "es",
    out_path: str | None = None,
) -> str:
    """Lightweight Spanish TTS with Piper ONNX (CPU)."""
    import numpy as np

    text = (text or "").strip()
    if not text:
        raise ValueError("Falta el texto a sintetizar.")
    if not piper_ready():
        raise ValueError(MISSING_TTS)
    root = piper_dir()
    config = json.loads((root / f"{PIPER_VOICE}.onnx.json").read_text(encoding="utf-8"))
    session = _session(root / f"{PIPER_VOICE}.onnx")
    phonemes = _spanish_phonemes(text)
    ids = _piper_ids(config, phonemes)
    infer = config.get("inference") or {}
    scales = np.array(
        [
            float(infer.get("noise_scale", 0.667)),
            float(infer.get("length_scale", 1.0)),
            float(infer.get("noise_w", 0.8)),
        ],
        dtype=np.float32,
    )
    feeds = {
        "input": np.asarray([ids], dtype=np.int64),
        "input_lengths": np.asarray([len(ids)], dtype=np.int64),
        "scales": scales,
    }
    audio = session.run(None, feeds)[0]
    sr = int((config.get("audio") or {}).get("sample_rate") or 22050)
    dest = out_path or os.path.join(str(tts_root()), "piper_out.wav")
    return _write_wav(dest, audio, sr)


def synthesize_line(
    text: str,
    *,
    mode: str,
    ref_audio_path: str | None = None,
    language: str = "es",
    exaggeration: float = 0.5,
    out_path: str | None = None,
) -> str:
    mode = (mode or "").strip().lower()
    if mode in {"rvc", "piper", "piper_onnx", "biblioteca"}:
        if piper_ready():
            return synthesize_piper(text, language=language, out_path=out_path)
        if chatterbox_ready() and ref_audio_path:
            return synthesize_chatterbox(
                text,
                ref_audio_path,
                language=language,
                exaggeration=exaggeration,
                out_path=out_path,
            )
        raise ValueError(MISSING_TTS)
    try:
        return synthesize_chatterbox(
            text,
            ref_audio_path or "",
            language=language,
            exaggeration=exaggeration,
            out_path=out_path,
        )
    except Exception:
        if piper_ready():
            return synthesize_piper(text, language=language, out_path=out_path)
        raise
