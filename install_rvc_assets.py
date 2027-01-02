"""Download public support weights for first-time install (RVC + UVR).

Sources:
- RVC: Hugging Face lj1995/VoiceConversionWebUI (public)
- UVR: GitHub TRvlvr/model_repo (public ONNX)

Prefers a local can (/opt/audio-separator-models) or files already on disk.
Does not upload anything.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

from library import ensure_dirs, rvc_support_dir

REPO = "lj1995/VoiceConversionWebUI"
UVR_DOWNLOAD_LINK = (
    "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/"
)
UVR_MODELS = (
    "UVR-MDX-NET-Voc_FT.onnx",
    "UVR_MDXNET_KARA_2.onnx",
    "Reverb_HQ_By_FoxJoy.onnx",
    "UVR-MDX-NET-Inst_HQ_4.onnx",
)
CAN_ENV = "AUDIO_SEPARATOR_CAN"
DEFAULT_CAN = "/opt/audio-separator-models"

# Relative paths inside the HF repo → local names under library/models/rvc/
# Each local name → candidate paths inside the HF repo (first that exists wins).
FCPE_URL = (
    "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/predictors/fcpe.pt"
)

HF_FILE_CANDIDATES = {
    "rmvpe.pt": ("rmvpe.pt", "rmvpe/rmvpe.pt", "assets/rmvpe/rmvpe.pt"),
    "f0G40k.pth": (
        "pretrained_v2/f0G40k.pth",
        "pretrained/f0G40k.pth",
        "assets/pretrained_v2/f0G40k.pth",
    ),
    "f0D40k.pth": (
        "pretrained_v2/f0D40k.pth",
        "pretrained/f0D40k.pth",
        "assets/pretrained_v2/f0D40k.pth",
    ),
}

# Optional 48 kHz bases for the Máxima preset. Missing files do not block install.
HF_OPTIONAL_CANDIDATES = {
    "f0G48k.pth": (
        "pretrained_v2/f0G48k.pth",
        "pretrained/f0G48k.pth",
        "assets/pretrained_v2/f0G48k.pth",
    ),
    "f0D48k.pth": (
        "pretrained_v2/f0D48k.pth",
        "pretrained/f0D48k.pth",
        "assets/pretrained_v2/f0D48k.pth",
    ),
}

HF_HUBERT_DIR = {
    "hubert_base/config.json": "config.json",
    "hubert_base/preprocessor_config.json": "preprocessor_config.json",
    "hubert_base/pytorch_model.bin": "pytorch_model.bin",
}


def _root() -> Path:
    ensure_dirs()
    return Path(rvc_support_dir())


def package_uvr_models_dir() -> Path:
    """Bundled ONNX next to the code. Read-only inside a signed .app."""
    return Path(__file__).resolve().parent / "mdx_models"


def uvr_models_dir() -> Path:
    """Writable UVR folder under app data. Never the package tree."""
    from app_env import data_dir

    path = Path(data_dir()) / "mdx_models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_uvr_file(name: str) -> Path | None:
    for root in (uvr_models_dir(), package_uvr_models_dir()):
        path = root / name
        if path.is_file() and path.stat().st_size > 0:
            return path
    return None


def can_root() -> Path:
    return Path(os.environ.get(CAN_ENV) or DEFAULT_CAN)


def missing_uvr_assets() -> list[str]:
    missing = []
    for name in UVR_MODELS:
        if resolve_uvr_file(name) is None:
            missing.append(name)
    return missing


def uvr_assets_ready() -> bool:
    return not missing_uvr_assets()


def missing_rvc_assets() -> list[str]:
    """Human-readable list of missing install pieces."""
    root = _root()
    missing = []
    for local in HF_FILE_CANDIDATES:
        path = root / local
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(local)
    fcpe = root / "fcpe.pt"
    if not fcpe.is_file() or fcpe.stat().st_size == 0:
        missing.append("fcpe.pt")
    hubert_dir = root / "hubert_base"
    need = ("config.json", "preprocessor_config.json")
    for name in need:
        if not (hubert_dir / name).is_file():
            missing.append(f"hubert_base/{name}")
    has_weights = (hubert_dir / "model.safetensors").is_file() or (
        hubert_dir / "pytorch_model.bin"
    ).is_file()
    if not has_weights:
        missing.append("hubert_base/model.safetensors")
    return missing


def rvc_assets_ready() -> bool:
    return not missing_rvc_assets()


def missing_first_install_assets() -> list[str]:
    return missing_uvr_assets() + missing_rvc_assets()


def first_install_ready() -> bool:
    return uvr_assets_ready() and rvc_assets_ready()


def rvc_webui_root() -> Path:
    return Path(__file__).resolve().parent / "third_party" / "vc"


def ensure_rvc_webui(log=None) -> str | None:
    """Train uses vendored Applio (third_party/vc). No extra git clone."""
    dest = rvc_webui_root()
    train_py = dest / "rvc" / "train" / "train.py"
    if train_py.is_file():
        if log:
            log("OK motor de entrenamiento")
        return None
    raise RuntimeError(
        "Falta third_party/vc. Entrenar necesita el motor Applio vendido en el repo."
    )


def _link_or_copy(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    src = src.resolve()
    try:
        os.link(src, dest)
    except OSError:
        try:
            os.symlink(src, dest)
        except OSError:
            shutil.copy2(src, dest)


_DESKTOP_OFFLINE_ENV = (
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "HF_DATASETS_OFFLINE",
)


def _env_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no"}


@contextlib.contextmanager
def _allow_hub_download():
    """Completar instalación may fetch Hub weights. desktop.py sets HF offline."""
    saved = {key: os.environ.get(key) for key in _DESKTOP_OFFLINE_ENV}
    had_offline = _env_truthy(saved.get("HF_HUB_OFFLINE")) or _env_truthy(
        saved.get("TRANSFORMERS_OFFLINE")
    )
    for key in _DESKTOP_OFFLINE_ENV:
        os.environ.pop(key, None)
    hub_constants = None
    previous = None
    try:
        import huggingface_hub.constants as hub_constants

        previous = hub_constants.HF_HUB_OFFLINE
        hub_constants.HF_HUB_OFFLINE = False
        yield
    finally:
        if hub_constants is not None:
            hub_constants.HF_HUB_OFFLINE = True if had_offline else previous
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _download(repo_file: str, dest: Path, cache_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    if REPO.startswith("/"):
        raise RuntimeError(f"repo_id inválido: {REPO}")
    token = None
    try:
        from gpu_secrets import get as _secret

        token = _secret("HF_TOKEN")
    except Exception:
        token = None
    with _allow_hub_download():
        cached = hf_hub_download(
            repo_id=REPO,
            filename=repo_file,
            cache_dir=str(cache_dir) if cache_dir else None,
            token=token or None,
        )
    _link_or_copy(Path(cached), dest)


def _http_download(url: str, dest: Path, log=None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if log:
        log(f"Descargando {dest.name}…")
    request = urllib.request.Request(url, headers={"User-Agent": "AudioSeparator"})
    with urllib.request.urlopen(request, timeout=120) as response, open(
        tmp, "wb"
    ) as handle:
        shutil.copyfileobj(response, handle)
    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Descarga vacía: {dest.name}")
    tmp.replace(dest)


def _torch_load(path: Path, weights_only: bool = True):
    import torch

    return torch.load(str(path), map_location="cpu", weights_only=weights_only)


def _hubert_pt_is_fairseq(path: Path) -> bool:
    """True if hubert_base.pt is ContentVec/fairseq, not a misnamed RVC .pth."""
    if not path.is_file() or path.stat().st_size < 80_000_000:
        return False
    try:
        state = _torch_load(path)
    except Exception:
        # Fairseq pickles no cargan con weights_only; no ejecutamos pickle.
        return True
    if not isinstance(state, dict):
        return False
    # RVC infer weights look like this — reject them.
    if "weight" in state and "sr" in state and "f0" in state:
        return False
    return "model" in state or "args" in state or "best_loss" in state


def _ensure_safetensors(hubert_dir: Path) -> None:
    """Torch 2.2 + transformers recent: prefer safetensors over .bin."""
    sft = hubert_dir / "model.safetensors"
    bin_path = hubert_dir / "pytorch_model.bin"
    if sft.is_file() and sft.stat().st_size > 0:
        if bin_path.is_file():
            bin_path.unlink()
        return
    if not bin_path.is_file():
        raise FileNotFoundError(bin_path)
    from safetensors.torch import save_file

    state = _torch_load(bin_path, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state and len(state) < 5:
        state = state["state_dict"]
    tensors = {
        k: v.detach().contiguous()
        for k, v in state.items()
        if hasattr(v, "detach")
    }
    save_file(tensors, str(sft))
    bin_path.unlink()


def install_uvr_assets(log=None) -> list[str]:
    """Put the four public UVR ONNX files into mdx_models/. Prefer local can.

    Only fetches files that are missing. Already-present ONNX are left alone.
    """
    def _log(msg: str):
        if log:
            log(msg)

    dest_dir = uvr_models_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    can_dir = can_root() / "mdx_models"
    written: list[str] = []

    for name in UVR_MODELS:
        dest = dest_dir / name
        if dest.is_file() and dest.stat().st_size > 0:
            _log(f"OK {name}")
            continue
        can_file = can_dir / name
        if can_file.is_file() and can_file.stat().st_size > 0:
            _log(f"Usando lata local {name}")
            _link_or_copy(can_file, dest)
            written.append(name)
            continue
        url = UVR_DOWNLOAD_LINK + name
        try:
            _http_download(url, dest, log=_log)
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            raise RuntimeError(f"No se pudo instalar {name}: {exc}") from exc
        _log(f"Listo {name} ({dest.stat().st_size} bytes)")
        written.append(name)

    left = missing_uvr_assets()
    if left:
        raise RuntimeError("Siguen faltando ONNX: " + ", ".join(left))
    _log("Instalación de modelos UVR completa.")
    return written


def install_rvc_assets(log=None) -> list[str]:
    """Download missing RVC weights. Returns list of files written/updated."""
    def _log(msg: str):
        if log:
            log(msg)

    root = _root()
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    cache.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def _fetch_named(local_name: str, candidates: tuple) -> str | None:
        dest = root / local_name
        if dest.is_file() and dest.stat().st_size > 0:
            _log(f"OK {local_name}")
            return None
        last_err = None
        for repo_file in candidates:
            try:
                _log(f"Descargando {local_name} ← {repo_file}…")
                _download(repo_file, dest, cache)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                _log(f"  no en {repo_file}: {exc}")
        if last_err is not None or not dest.is_file():
            raise RuntimeError(f"No se pudo bajar {local_name}: {last_err}")
        _log(f"Listo {local_name} ({dest.stat().st_size} bytes)")
        return local_name

    from concurrent.futures import ThreadPoolExecutor, as_completed

    jobs = list(HF_FILE_CANDIDATES.items())
    with ThreadPoolExecutor(max_workers=min(4, len(jobs) or 1)) as pool:
        futs = [pool.submit(_fetch_named, name, cands) for name, cands in jobs]
        for fut in as_completed(futs):
            got = fut.result()
            if got:
                written.append(got)

    fcpe_dest = root / "fcpe.pt"
    if fcpe_dest.is_file() and fcpe_dest.stat().st_size > 0:
        _log("OK fcpe.pt")
    else:
        can_fcpe = can_root() / "rvc" / "fcpe.pt"
        if can_fcpe.is_file() and can_fcpe.stat().st_size > 0:
            _log("Usando lata local fcpe.pt")
            _link_or_copy(can_fcpe, fcpe_dest)
            written.append("fcpe.pt")
        else:
            try:
                _http_download(FCPE_URL, fcpe_dest, log=_log)
            except (urllib.error.URLError, OSError, RuntimeError) as exc:
                raise RuntimeError(f"No se pudo instalar fcpe.pt: {exc}") from exc
            _log(f"Listo fcpe.pt ({fcpe_dest.stat().st_size} bytes)")
            written.append("fcpe.pt")

    for local_name, candidates in HF_OPTIONAL_CANDIDATES.items():
        dest = root / local_name
        if dest.is_file() and dest.stat().st_size > 0:
            _log(f"OK {local_name}")
            continue
        fetched = False
        for repo_file in candidates:
            try:
                _log(f"Descargando {local_name} ← {repo_file}…")
                _download(repo_file, dest, cache)
                fetched = True
                written.append(local_name)
                break
            except Exception as exc:
                _log(f"  opcional {local_name} no en {repo_file}: {exc}")
        if not fetched:
            _log(f"Sigo sin {local_name}: Máxima usará 40 kHz.")

    hubert_dir = root / "hubert_base"
    hubert_dir.mkdir(parents=True, exist_ok=True)
    for repo_file, local_name in HF_HUBERT_DIR.items():
        dest = hubert_dir / local_name
        # Skip bin download if safetensors already present
        if local_name == "pytorch_model.bin" and (
            hubert_dir / "model.safetensors"
        ).is_file():
            continue
        if dest.is_file() and dest.stat().st_size > 0:
            _log(f"OK hubert_base/{local_name}")
            continue
        if local_name == "pytorch_model.bin" and (
            hubert_dir / "model.safetensors"
        ).is_file():
            continue
        _log(f"Descargando hubert_base/{local_name}…")
        _download(repo_file, dest, cache)
        written.append(f"hubert_base/{local_name}")

    _log("Convirtiendo HuBERT a safetensors (Mac Intel / torch 2.2)…")
    _ensure_safetensors(hubert_dir)
    if (hubert_dir / "model.safetensors").is_file():
        written.append("hubert_base/model.safetensors")

    try:
        got_engine = ensure_rvc_webui(log=_log)
        if got_engine:
            written.append(got_engine)
    except Exception as exc:
        _log(str(exc))

    left = missing_rvc_assets()
    if left:
        raise RuntimeError("Siguen faltando: " + ", ".join(left))
    _log("Instalación de pesos RVC completa.")
    return written


def install_first_time_assets(log=None) -> list[str]:
    """One-shot first install: only what is missing (UVR ONNX then RVC)."""
    written: list[str] = []
    if missing_uvr_assets():
        written.extend(install_uvr_assets(log=log))
    elif log:
        log("OK modelos UVR")
    if missing_rvc_assets():
        written.extend(install_rvc_assets(log=log))
    elif log:
        log("OK pesos RVC")
    return written


if __name__ == "__main__":
    def _print(msg):
        print(msg, flush=True)

    if first_install_ready():
        print("Ya están UVR y RVC.")
    else:
        print("Faltan:", ", ".join(missing_first_install_assets()))
        install_first_time_assets(log=_print)
