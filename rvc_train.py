"""CPU training through the vendored Applio stack in third_party/vc."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import train_run
from cpu_threads import apply_thread_env
from library import ensure_dirs, rvc_support_dir

APP_ROOT = Path(__file__).resolve().parent
RVC_ROOT = APP_ROOT / "third_party" / "vc"
SR = "40k"
SR_HZ = 40000
VERSION = "v2"
# CPU-Mac defaults. Presets: rápido 12 / calidad 30 / máxima 60.
# Checkpoints and infer weights every five epochs.
EPOCHS_DEFAULT = 30
SAVE_EVERY_EPOCH = 5
SAVE_EVERY_WEIGHTS = "1"
# Applio layout (not official RVC-WebUI 0_gt_wavs / 3_feature768).
_FEATURE_DIRS = (
    "sliced_audios",
    "sliced_audios_16k",
    "f0",
    "f0_voiced",
    "extracted",
)
BATCH = 1
# macOS + librosa/numba in a ProcessPool is an OpenMP crash on Intel.
WORKERS = 1 if sys.platform == "darwin" else 2
# Applio train.py uses os._exit(2333333) on a successful finish.
_TRAIN_OK_CODES = {0, 2333333}


def _epochs(override=None):
    raw = override if override is not None else os.environ.get(
        "RVC_TRAIN_EPOCHS", str(EPOCHS_DEFAULT)
    )
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = EPOCHS_DEFAULT
    return max(1, value)


def require_rvc_webui():
    """Train engine is the vendored Applio tree, not a git clone of RVC-WebUI."""
    if not (RVC_ROOT / "rvc" / "train" / "train.py").is_file():
        raise ValueError(
            "Falta third_party/vc (motor Applio de entrenamiento)."
        )


def _engine_python() -> str:
    """Prefer the isolated conversion/train venv (transformers + librosa).

    Bundled apps keep venv-vc next to Resources/venv, not under Resources/app.
    If that interpreter is missing, fall back to the main app venv.
    """
    try:
        from vc_runner import vc_python

        py = vc_python()
        if os.path.isfile(py) and os.access(py, os.X_OK):
            return py
    except Exception:
        pass
    return sys.executable


def _is_transformers_hubert(path: Path) -> bool:
    """Train needs Transformers layout: config.json + safetensors or .bin."""
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = any(
        (path / name).is_file()
        for name in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
        )
    )
    return has_config and has_weights


def require_train_assets():
    ensure_dirs()
    root = Path(rvc_support_dir())
    hubert_dir = root / "hubert_base"
    rmvpe = root / "rmvpe.pt"
    fcpe = root / "fcpe.pt"
    g = root / "f0G40k.pth"
    d = root / "f0D40k.pth"
    g48 = root / "f0G48k.pth"
    d48 = root / "f0D48k.pth"
    missing = []
    hubert = None
    if _is_transformers_hubert(hubert_dir):
        hubert = hubert_dir
    else:
        missing.append(
            "hubert_base/ (Transformers: config.json + model.safetensors o pytorch_model.bin)"
        )
    for label, path in (
        ("rmvpe.pt", rmvpe),
        ("fcpe.pt", fcpe),
        ("f0G40k.pth", g),
        ("f0D40k.pth", d),
    ):
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(label)
    if missing:
        raise ValueError(
            "Faltan pesos para entrenar. Pulsá Completar instalación: "
            + ", ".join(missing)
        )
    has_48k = (
        g48.is_file()
        and g48.stat().st_size > 0
        and d48.is_file()
        and d48.stat().st_size > 0
    )
    return {
        "hubert": hubert,
        "rmvpe": rmvpe,
        "fcpe": fcpe,
        "g": g,
        "d": d,
        "g48": g48 if has_48k else None,
        "d48": d48 if has_48k else None,
    }


def _features_ready(exp_dir: Path) -> bool:
    feat = exp_dir / "extracted"
    if not feat.is_dir():
        return False
    try:
        return any(path.suffix == ".npy" for path in feat.iterdir())
    except OSError:
        return False


def _dataset_fingerprint(dataset_files) -> str:
    import hashlib

    rows = []
    for item in dataset_files or []:
        path = _src_path(item)
        if not path or not os.path.isfile(path):
            continue
        stat = os.stat(path)
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        rows.append(
            {
                "path": os.path.abspath(path),
                "size": int(stat.st_size),
                "mtime": int(stat.st_mtime),
                "sha256": digest.hexdigest(),
            }
        )
    rows.sort(key=lambda row: row["path"])
    blob = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _fingerprint_path(exp_dir: Path) -> Path:
    return Path(exp_dir) / "dataset.sha256"


def _stored_fingerprint(exp_dir: Path) -> str | None:
    path = _fingerprint_path(exp_dir)
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _write_fingerprint(exp_dir: Path, fingerprint: str) -> None:
    Path(exp_dir).mkdir(parents=True, exist_ok=True)
    _fingerprint_path(exp_dir).write_text(fingerprint + "\n", encoding="utf-8")


def _can_resume_features(exp_dir: Path, dataset_files) -> bool:
    if not _features_ready(exp_dir):
        return False
    stored = _stored_fingerprint(exp_dir)
    if not stored:
        return False
    return stored == _dataset_fingerprint(dataset_files)


def _library_root() -> Path:
    package = Path(__file__).resolve().parent
    if APP_ROOT.resolve() != package:
        return APP_ROOT / "library"
    return train_run.library_root()


def _ckpt_dir(exp_name: str) -> Path:
    return train_run.ckpt_dir(exp_name)


def _needs_ckpt_copy(src: Path, dest: Path) -> bool:
    if not dest.is_file():
        return True
    try:
        return (
            src.stat().st_mtime > dest.stat().st_mtime
            or src.stat().st_size != dest.stat().st_size
        )
    except OSError:
        return True


def publish_infer_weight(exp_name, log_path: Path | None = None) -> Path | None:
    """Copy the ~50 MB infer .pth into Convertir. Never opens G_/D_ or torch."""
    small = _find_small_weight(exp_name)
    if small is None:
        return None
    try:
        path = train_run.voice_dir(exp_name) / f"{exp_name}.pth"
        if small.resolve() != path.resolve():
            shutil.copy2(small, path)
    except Exception:
        return None
    if log_path is not None:
        try:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"[library] pth -> {path} ({path.stat().st_size} bytes)\n")
        except OSError:
            pass
    return path


def snapshot_checkpoints(exp_name: str, *, heavy: bool = False) -> list[Path]:
    """Copy infer .pth first. G_/D_ only if heavy=True. Never raises."""
    copied: list[Path] = []
    try:
        dest = _ckpt_dir(exp_name)
        logs = logs_root() / exp_name
        weights = weights_root()
        infer_sources: list[Path] = []
        if weights.is_dir():
            infer_sources.extend(
                path
                for path in weights.glob(f"{exp_name}*.pth")
                if _is_infer_weight(path)
            )
        for src in infer_sources:
            try:
                target = dest / src.name
                if _needs_ckpt_copy(src, target):
                    shutil.copy2(src, target)
                    copied.append(target)
            except OSError:
                continue
        publish_infer_weight(exp_name)
        if not heavy:
            return copied
        heavy_sources: list[Path] = []
        if logs.is_dir():
            heavy_sources.extend(logs.glob("G_*.pth"))
            heavy_sources.extend(logs.glob("D_*.pth"))
        for src in heavy_sources:
            try:
                target = dest / src.name
                if _needs_ckpt_copy(src, target):
                    shutil.copy2(src, target)
                    copied.append(target)
            except OSError:
                continue
    except Exception:
        return copied
    return copied


def train_running(exp_name: str) -> str | None:
    """Return a command line if Applio train.py is alive for this experiment."""
    try:
        out = subprocess.check_output(["ps", "ax", "-o", "command="], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None
    needle = f"-e {exp_name} "
    for line in out.splitlines():
        parts = line.split()
        applio = "rvc/train/train.py" in line or "rvc.train.train" in line
        webui = "train.train" in line and needle in line
        if applio and exp_name in parts:
            return line.strip()
        if webui:
            return line.strip()
    return None


def _run(
    cmd,
    log_path: Path,
    progress=None,
    frac=None,
    desc=None,
    detach=False,
    exp_name=None,
    total_epochs=None,
):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(RVC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["RVC_AUDIO_FORCE_CPU"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["USE_LIBUV"] = "0"
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    apply_thread_env(env)
    from cpu_threads import default_cpu_threads

    threads = default_cpu_threads()
    env["OMP_NUM_THREADS"] = threads
    env["MKL_NUM_THREADS"] = threads
    try:
        from rvc_engine import local_fcpe_path, local_hubert_path, local_rmvpe_path

        hubert = local_hubert_path()
        rmvpe = local_rmvpe_path()
        fcpe = local_fcpe_path()
        if hubert:
            env["AUDIO_SEPARATOR_HUBERT_DIR"] = hubert
        if rmvpe:
            env["AUDIO_SEPARATOR_RMVPE"] = rmvpe
        if fcpe:
            env["AUDIO_SEPARATOR_FCPE"] = fcpe
    except Exception:
        pass
    env["AUDIO_SEPARATOR_RVC_LOGS"] = str(logs_root())
    env["AUDIO_SEPARATOR_RVC_WEIGHTS"] = str(weights_root())
    env["AUDIO_SEPARATOR_RVC_INDICES"] = str(indices_root())
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    try:
        from youtube_lib import ffmpeg_binary

        ffmpeg = ffmpeg_binary()
        if ffmpeg:
            env["PATH"] = os.path.dirname(ffmpeg) + os.pathsep + env.get("PATH", "")
    except Exception:
        pass
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(RVC_ROOT),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=detach,
        )
    last = ""
    try:
        offset = log_path.stat().st_size
    except OSError:
        offset = 0
    while proc.poll() is None:
        last, offset = _tail_train_log(
            log_path, offset, last, progress, frac, total_epochs, exp_name
        )
        time.sleep(0.25)
    last, offset = _tail_train_log(
        log_path, offset, last, progress, frac, total_epochs, exp_name
    )
    code = proc.wait()
    if code not in _TRAIN_OK_CODES:
        err = last or ""
        raise RuntimeError(err[-1500:] if err else f"Falló: {' '.join(cmd)}")
    if desc and progress is not None:
        try:
            progress(frac if frac is not None else 0, desc=desc)
        except Exception:
            pass


def _tail_train_log(log_path, offset, last, progress, frac, total_epochs, exp_name):
    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            handle.seek(offset)
            chunk = handle.read()
            offset = handle.tell()
    except OSError:
        return last, offset
    for line in chunk.splitlines():
        last = (line or "").strip()
        frac_now = frac
        if total_epochs and last:
            match = re.search(
                r"(?:Training epoch:\s*|epoch=)(\d+)", last
            )
            pace = re.search(r"([\d.]+)\s*s/it", last)
            step = re.search(r"(\d+)/(\d+)", last)
            if match:
                epoch = int(match.group(1))
                frac_now = 0.45 + 0.5 * min(epoch / max(int(total_epochs), 1), 1.0)
            if pace and total_epochs:
                try:
                    sec_it = float(pace.group(1))
                    epoch_now = int(match.group(1)) if match else 1
                    done, width = (int(step.group(1)), int(step.group(2))) if step else (0, 0)
                    remain_it = max(0, width - done) if width else 0
                    remain_epochs = max(0, int(total_epochs) - epoch_now)
                    remain_s = remain_it * sec_it + remain_epochs * max(width, 1) * sec_it
                    last = f"{last} · faltan ~{max(1, int(round(remain_s / 60.0)))} min"
                except (TypeError, ValueError):
                    pass
        if progress is not None and last:
            try:
                progress(frac_now if frac_now is not None else 0, desc=last[:80])
            except Exception:
                pass
    return last, offset


def _replace_with_link(src: Path, dest: Path):
    """Point dest at src (symlink). Copy only if the OS refuses links."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = src.resolve()
    if dest.exists() or dest.is_symlink():
        if dest.is_dir() and not dest.is_symlink():
            shutil.rmtree(dest)
        else:
            dest.unlink()
    try:
        os.symlink(src, dest)
        return
    except OSError:
        pass
    if src.is_dir():
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)


def _rvc_data_base() -> Path:
    from app_env import data_dir

    return Path(data_dir()) / "RVC"


def logs_root() -> Path:
    env = os.environ.get("AUDIO_SEPARATOR_RVC_LOGS")
    if env:
        return Path(env)
    repo = RVC_ROOT / "logs"
    if repo.exists() or repo.is_symlink():
        return repo
    return _rvc_data_base() / "logs"


def weights_root() -> Path:
    env = os.environ.get("AUDIO_SEPARATOR_RVC_WEIGHTS")
    if env:
        return Path(env)
    repo = RVC_ROOT / "assets" / "weights"
    if repo.exists() or repo.is_symlink():
        return repo
    return _rvc_data_base() / "weights"


def indices_root() -> Path:
    env = os.environ.get("AUDIO_SEPARATOR_RVC_INDICES")
    if env:
        return Path(env)
    repo = RVC_ROOT / "assets" / "indices"
    if repo.exists() or repo.is_symlink():
        return repo
    return _rvc_data_base() / "indices"


def bind_outside(repo_path: Path, outside: Path) -> Path:
    """Move a generated directory out of the repo and leave a symlink."""
    outside.mkdir(parents=True, exist_ok=True)
    parent = repo_path.parent
    writable = os.access(str(parent), os.W_OK) if parent.exists() else False
    if not writable:
        return outside.resolve()
    if repo_path.is_symlink():
        return repo_path.resolve()
    if repo_path.is_dir():
        for child in list(repo_path.iterdir()):
            dest = outside / child.name
            if dest.exists() or dest.is_symlink():
                continue
            shutil.move(str(child), str(dest))
        leftover = list(repo_path.iterdir())
        if leftover:
            names = ", ".join(path.name for path in leftover[:5])
            raise RuntimeError(f"Siguen archivos en el repo: {names}")
        repo_path.rmdir()
    elif repo_path.exists():
        raise RuntimeError(f"{repo_path} no es una carpeta.")
    try:
        repo_path.symlink_to(outside.resolve(), target_is_directory=True)
    except OSError:
        return outside.resolve()
    return outside.resolve()


def ensure_rvc_outputs_outside() -> None:
    from app_env import data_dir

    base = Path(data_dir()) / "RVC"
    logs = base / "logs"
    weights = base / "weights"
    indices = base / "indices"
    logs.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    indices.mkdir(parents=True, exist_ok=True)
    os.environ["AUDIO_SEPARATOR_RVC_LOGS"] = str(logs)
    os.environ["AUDIO_SEPARATOR_RVC_WEIGHTS"] = str(weights)
    os.environ["AUDIO_SEPARATOR_RVC_INDICES"] = str(indices)
    bind_outside(RVC_ROOT / "logs", logs)
    bind_outside(RVC_ROOT / "assets" / "weights", weights)
    bind_outside(RVC_ROOT / "assets" / "indices", indices)


def _sync_assets(assets):
    """Point Applio at library HuBERT / RMVPE / f0G/D without copying bytes."""
    hubert = Path(assets["hubert"])
    os.environ["AUDIO_SEPARATOR_HUBERT_DIR"] = str(hubert)
    os.environ["AUDIO_SEPARATOR_RMVPE"] = str(assets["rmvpe"])
    if assets.get("fcpe"):
        os.environ["AUDIO_SEPARATOR_FCPE"] = str(assets["fcpe"])
    if not os.access(str(RVC_ROOT), os.W_OK):
        return
    pred = RVC_ROOT / "rvc" / "models" / "predictors"
    emb = RVC_ROOT / "rvc" / "models" / "embedders" / "contentvec"
    try:
        pred.mkdir(parents=True, exist_ok=True)
        emb.mkdir(parents=True, exist_ok=True)
    except OSError:
        return

    for name in (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "pytorch_model.bin",
    ):
        src = hubert / name
        if src.is_file():
            _replace_with_link(src, emb / name)
    if not (emb / "model.safetensors").is_file() and not (
        emb / "pytorch_model.bin"
    ).is_file():
        raise RuntimeError(
            "Tras sync no hay pesos HuBERT en embedders/contentvec "
            "(model.safetensors o pytorch_model.bin)."
        )

    _replace_with_link(Path(assets["rmvpe"]), pred / "rmvpe.pt")
    fcpe = assets.get("fcpe")
    if fcpe:
        _replace_with_link(Path(fcpe), pred / "fcpe.pt")


_SAVEE_HELPER = '''
def inference_weights_dir():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "assets", "weights")
    os.makedirs(path, exist_ok=True)
    return path


def inference_weight_path(name):
    base = os.path.basename(str(name))
    if not base.endswith(".pth"):
        base = "%s.pth" % base
    return os.path.join(inference_weights_dir(), base)
'''


def _ensure_savee_absolute():
    """RVC-WebUI is gitignored; patch savee so weights are not cwd-relative."""
    path = RVC_ROOT / "train" / "process_ckpt.py"
    if not path.is_file():
        return
    text = path.read_text(encoding="utf-8")
    if "def inference_weight_path" in text:
        return
    needle = "i18n = I18nAuto()\n"
    if needle in text:
        text = text.replace(needle, needle + "\n" + _SAVEE_HELPER.lstrip("\n"), 1)
    text = text.replace(
        'torch.save(opt, "assets/weights/%s.pth" % name)',
        "torch.save(opt, inference_weight_path(name))",
    )
    text = text.replace(
        'torch.save(ckpt, "assets/weights/%s" % name)',
        "torch.save(ckpt, inference_weight_path(name))",
    )
    path.write_text(text, encoding="utf-8")


def _src_path(value):
    if not value:
        return None
    if isinstance(value, dict):
        for key in ("path", "name", "orig_name"):
            item = value.get(key)
            if isinstance(item, str) and item:
                return item
        return None
    if isinstance(value, (list, tuple)) and value:
        return _src_path(value[0])
    if isinstance(value, (str, os.PathLike)):
        return str(value)
    return getattr(value, "name", None) or getattr(value, "path", None)


def _prepare_dataset(dataset_files, exp_name, sample_rate=None):
    dataset_dir = train_run.train_data_dir(exp_name)
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in dataset_files or []:
        path = _src_path(src)
        if not path or not os.path.isfile(path):
            continue
        ext = os.path.splitext(path)[1].lower() or ".wav"
        from youtube_lib import VIDEO_FILE_EXTS, extract_audio_from_media

        if ext in VIDEO_FILE_EXTS:
            dest = dataset_dir / f"sample_{count:04d}.wav"
            extract_audio_from_media(
                path, str(dest), sample_rate=int(sample_rate or SR_HZ), mono=True
            )
        else:
            shutil.copy2(path, dataset_dir / f"sample_{count:04d}{ext}")
        count += 1
    if count == 0:
        raise ValueError("Subí al menos un audio de la voz a entrenar.")
    return dataset_dir


def _stem_set(folder: Path, pattern: str):
    names = set()
    for path in folder.glob(pattern):
        name = path.name
        if name.endswith(".wav.npy"):
            names.add(name[: -len(".wav.npy")])
        elif name.endswith(".npy"):
            names.add(path.stem)
        elif name.endswith(".wav"):
            names.add(path.stem)
    return names


def _write_filelist_and_config(exp_dir: Path, sample_rate: int | None = None):
    gt = exp_dir / "sliced_audios"
    feat = exp_dir / "extracted"
    f0 = exp_dir / "f0"
    f0nsf = exp_dir / "f0_voiced"
    for folder in (gt, feat, f0, f0nsf):
        if not folder.is_dir():
            raise RuntimeError(f"Falta carpeta tras preprocess: {folder.name}")

    names = (
        _stem_set(gt, "*.wav")
        & _stem_set(feat, "*.npy")
        & _stem_set(f0, "*")
        & _stem_set(f0nsf, "*")
    )
    if not names:
        raise RuntimeError(
            "No hay audios válidos tras preprocess/F0/HuBERT. Revisá el dataset."
        )

    lines = []
    for name in sorted(names):
        f0_path = f0 / f"{name}.wav.npy"
        if not f0_path.is_file():
            f0_path = f0 / f"{name}.npy"
        f0nsf_path = f0nsf / f"{name}.wav.npy"
        if not f0nsf_path.is_file():
            f0nsf_path = f0nsf / f"{name}.npy"
        line = (
            f"{(gt / (name + '.wav')).as_posix()}|"
            f"{(feat / (name + '.npy')).as_posix()}|"
            f"{f0_path.as_posix()}|{f0nsf_path.as_posix()}|0"
        )
        lines.append(line)
    (exp_dir / "filelist.txt").write_text("\n".join(lines), encoding="utf-8")

    sr_hz = int(sample_rate or SR_HZ)
    template = RVC_ROOT / "rvc" / "configs" / f"{sr_hz}.json"
    if not template.is_file():
        raise RuntimeError(f"No está el config {template.relative_to(RVC_ROOT)}")
    config = json.loads(template.read_text(encoding="utf-8"))
    config.pop("speaker_info", None)
    (exp_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )


def _is_infer_weight(path: Path) -> bool:
    """True for extracted inference .pth. Never G_/D_ train dumps."""
    name = path.name.lower()
    if name.startswith("g_") or name.startswith("d_"):
        return False
    try:
        mb = path.stat().st_size / (1024 * 1024)
    except OSError:
        return False
    if re.search(r"_\d+e_\d+s\.pth$", name) and mb >= 8:
        return mb <= 200
    return 20 <= mb <= 150


def _find_small_weight(exp_name):
    """Prefer Applio `{exp}_{epoch}e_{step}s.pth`. Never return G_*.pth / D_*.pth."""
    search = []
    weights = weights_root()
    logs = logs_root() / exp_name
    if weights.is_dir():
        search.extend(weights.glob("*.pth"))
    if logs.is_dir():
        search.extend(logs.glob("*.pth"))
        search.extend(logs.glob(f"{exp_name}_*e_*s.pth"))
    if not search:
        return None
    exp = exp_name.lower()
    unique = []
    seen = set()
    for path in search:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    applio = [
        p
        for p in unique
        if _is_infer_weight(p) and re.search(rf"{re.escape(exp_name)}_\d+e_\d+s\.pth$", p.name, re.I)
    ]
    if applio:
        log_file = logs / "train.log" if logs.is_dir() else None
        if log_file is None or not log_file.is_file():
            try:
                log_file = train_run.log_path(exp_name)
            except Exception:
                log_file = None
        if log_file is not None and Path(log_file).is_file():
            try:
                from train_quality import parse_best_checkpoint, pick_weight_for_epoch

                text = Path(log_file).read_text(encoding="utf-8", errors="replace")
                best = parse_best_checkpoint(text)
                if best:
                    picked = pick_weight_for_epoch(
                        [str(p) for p in applio], best["epoch"], best.get("step")
                    )
                    if picked:
                        return Path(picked)
            except Exception:
                pass
        return max(applio, key=lambda p: p.stat().st_mtime)
    named = [p for p in unique if _is_infer_weight(p) and exp in p.name.lower()]
    pool = named or [p for p in unique if _is_infer_weight(p)]
    if not pool:
        return None
    return max(pool, key=lambda p: p.stat().st_mtime)


def _find_index(exp_name):
    search = []
    logs = logs_root() / exp_name
    indices = indices_root()
    if logs.is_dir():
        search.extend(logs.glob("*.index"))
    if indices.is_dir():
        search.extend(indices.glob("*.index"))
    real = [p for p in search if p.is_file()]
    if not real:
        return None
    exp = exp_name.lower()
    added = [
        p for p in real if "added" in p.name.lower() and exp in p.name.lower()
    ]
    if added:
        return max(added, key=lambda p: p.stat().st_size)
    named = [p for p in real if exp in p.name.lower()]
    if named:
        return max(named, key=lambda p: p.stat().st_size)
    return None


def _ensure_inference_weight(
    exp_name, log_path: Path | None = None, epochs=None
):
    """Prefer Applio extract `{exp}_*e_*s.pth`; else extract from G_*.pth."""
    def _log(msg: str):
        if log_path is None:
            return
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(msg.rstrip() + "\n")

    existing = _find_small_weight(exp_name)
    if existing is not None:
        _log(f"[weight] usando {existing} ({existing.stat().st_size} bytes)")
        return existing
    _log(f"[weight] no está infer .pth; fallback Applio extract_model desde G_*.pth")
    logs = logs_root() / exp_name
    g_candidates = sorted(
        logs.glob("G_*.pth"), key=lambda p: p.stat().st_mtime, reverse=True
    ) if logs.is_dir() else []
    if not g_candidates:
        _log("[weight] no hay G_*.pth para fallback")
        return None
    config_path = logs / "config.json"
    if not config_path.is_file():
        _log("[weight] falta config.json para fallback")
        return None
    logs.mkdir(parents=True, exist_ok=True)
    import torch
    from rvc_engine import _scan_model

    try:
        _scan_model(str(g_candidates[0]))
    except ValueError as exc:
        raise ValueError(
            "El checkpoint de train no pasó la revisión. No se abre."
        ) from exc
    try:
        ckpt = torch.load(
            str(g_candidates[0]), map_location="cpu", weights_only=True
        )
    except Exception as exc:
        raise ValueError(
            "No pude leer el checkpoint de train de forma segura."
        ) from exc
    weight = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    out = logs / f"{exp_name}_{epochs or _epochs()}e_0s.pth"
    prev = os.getcwd()
    sys_path = list(sys.path)
    try:
        os.chdir(str(RVC_ROOT))
        if str(RVC_ROOT) not in sys.path:
            sys.path.insert(0, str(RVC_ROOT))
        from rvc.train.process.extract_model import extract_model
        from rvc.train.utils import HParams

        config = json.loads(config_path.read_text(encoding="utf-8"))
        hps = HParams(**config)
        _log(f"[weight] fallback cwd={os.getcwd()} from {g_candidates[0].name}")
        extract_model(
            ckpt=weight,
            sr=SR_HZ,
            name=exp_name,
            model_path=str(out),
            epoch=epochs or _epochs(),
            step=0,
            hps=hps,
            vocoder="HiFiGAN",
        )
        _log(f"[weight] extract_model -> {out}")
    finally:
        os.chdir(prev)
        sys.path[:] = sys_path
    if not out.is_file():
        raise RuntimeError(f"No se pudo exportar weight de inferencia: {out}")
    _log(f"[weight] escrito {out} ({out.stat().st_size} bytes)")
    return out


def _publish_voice_to_library(exp_name, pth: Path, index: Path | None, log_path: Path):
    """Copy inference pth + index into Voces/<exp>/. One folder, no second copy."""
    folder = train_run.voice_dir(exp_name)
    canonical = folder / f"{exp_name}.pth"
    if pth.resolve() != canonical.resolve():
        shutil.copy2(pth, canonical)
    index_dest = None
    if index is not None and index.is_file():
        index_dest = folder / f"{exp_name}.index"
        if index.resolve() != index_dest.resolve():
            shutil.copy2(index, index_dest)
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(
            f"[library] pth -> {canonical} ({canonical.stat().st_size} bytes)\n"
        )
        if index_dest:
            log.write(f"[library] index -> {index_dest}\n")
        else:
            log.write("[library] sin index (convert igual puede usar el .pth)\n")
    return str(canonical), (str(index_dest) if index_dest else None)


def finish_train_publish(exp_name, log_path, total, progress=None, py=None):
    """Publish infer .pth before index / G_/D_ copies. Writes published.json."""
    pth = publish_infer_weight(exp_name, log_path)
    if pth is None:
        exported = train_run.export_weight(exp_name, log_path, total)
        if not exported:
            raise RuntimeError(
                "Train terminó sin .pth de inferencia. "
                f"{RVC_ROOT / 'assets' / 'weights' / (exp_name + '.pth')}"
            )
        pth = Path(exported)
    dest_pth, dest_index = _publish_voice_to_library(
        exp_name, Path(pth), _find_index(exp_name), log_path
    )
    train_run.write_published(
        exp_name, ok=True, pth=dest_pth, index=dest_index
    )
    if progress is not None:
        try:
            progress(1.0, desc="Modelo listo")
        except Exception:
            pass
    indices_dir = indices_root()
    indices_dir.mkdir(parents=True, exist_ok=True)
    runner = py or _engine_python()
    exp_dir = logs_root() / exp_name
    try:
        _run(
            [
                runner,
                str(RVC_ROOT / "rvc" / "train" / "process" / "extract_index.py"),
                str(exp_dir),
                "Auto",
            ],
            log_path,
            progress=progress,
            frac=0.9,
            desc="Índice…",
        )
        dest_pth, dest_index = _publish_voice_to_library(
            exp_name, Path(dest_pth), _find_index(exp_name), log_path
        )
        train_run.write_published(
            exp_name, ok=True, pth=dest_pth, index=dest_index
        )
    except Exception as exc:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n[index] omitido: {exc}\n")
    discard_run_scratch(exp_name)
    return dest_pth, dest_index


def garbage_collect_train_artifacts(exp_name: str) -> dict[str, int]:
    """Remove published-run scratch without touching the canonical voice files.

    The final ``Voces/<exp>/<exp>.pth`` is the guard: until it exists, no cleanup
    runs.  This removes all periodic inference exports, large G_/D_ checkpoints,
    extracted feature logs, copied input audio, and local checkpoint snapshots.
    The optional ``.index`` beside the canonical model is never targeted.
    """
    voice = train_run.voice_dir(exp_name)
    canonical = voice / f"{exp_name}.pth"
    removed = {"weights": 0, "logs": 0, "entrada": 0, "snapshots": 0}
    if not canonical.is_file():
        return removed

    weights = weights_root()
    if weights.is_dir():
        for path in weights.glob(f"{exp_name}_e*_s*.pth"):
            if path.is_file() and not path.is_symlink():
                try:
                    path.unlink()
                    removed["weights"] += 1
                except OSError:
                    pass

    # RVC logs contain only this experiment's G_/D_ files, features and config.
    # Remove the whole experiment directory after publication, but never follow
    # an unexpected symlink supplied by a malformed experiment directory.
    logs = logs_root() / exp_name
    if logs.is_dir() and not logs.is_symlink():
        try:
            shutil.rmtree(logs)
            removed["logs"] = 1
        except OSError:
            pass

    entrada = voice / "entrada"
    if entrada.is_dir() and not entrada.is_symlink():
        try:
            shutil.rmtree(entrada)
            removed["entrada"] = 1
        except OSError:
            pass

    # snapshot_checkpoints() stores optional heavy/infer copies under trabajo.
    snapshots = voice / "trabajo" / "ckpt"
    if snapshots.is_dir() and not snapshots.is_symlink():
        try:
            shutil.rmtree(snapshots)
            removed["snapshots"] = 1
        except OSError:
            pass
    return removed


def discard_run_scratch(exp_name: str) -> dict[str, int]:
    """Compatibility wrapper for the post-publish train-artifact GC."""
    return garbage_collect_train_artifacts(exp_name)


def _clear_log_scratch(logs: Path) -> None:
    """Legacy helper retained for callers that want non-directory cleanup."""
    if logs.is_dir() and not logs.is_symlink():
        for path in logs.iterdir():
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                elif path.is_file() or path.is_symlink():
                    path.unlink()
            except OSError:
                pass


def train_voice(
    exp_name,
    dataset_files,
    epochs=None,
    progress=None,
    sample_rate=None,
    preset=None,
    already_vocal=False,
):
    if os.environ.get("RVC_TRAIN_SUPERVISOR") == "1":
        return execute_train(
            exp_name,
            dataset_files,
            epochs=epochs,
            progress=progress,
            already_vocal=already_vocal,
        )
    require_rvc_webui()
    require_train_assets()
    exp_name = "".join(
        c if c.isalnum() or c in "-_" else "_" for c in (exp_name or "").strip()
    )
    if not exp_name:
        raise ValueError("Poné un nombre para la voz.")
    if preset:
        from train_quality import train_preset

        chosen = train_preset(preset)
        if epochs is None:
            epochs = chosen.get("epochs")
        if sample_rate is None:
            sample_rate = chosen.get("sample_rate")
    total = _epochs(epochs)
    running = train_running(exp_name)
    if running:
        raise ValueError(
            f"{exp_name} sigue entrenando. No lo relances. "
            "Cerrar la ventana no lo corta."
        )
    import occupancy

    occupancy.acquire(occupancy.HOLD_TRAIN, exp_name)
    files = []
    for item in dataset_files or []:
        path = _src_path(item)
        if path:
            files.append(path)
    if not files:
        occupancy.release(occupancy.HOLD_TRAIN)
        raise ValueError("Subí al menos un audio de la voz a entrenar.")
    job = train_run.write_job(
        exp_name,
        files,
        total,
        sample_rate=sample_rate,
        preset=preset,
        already_vocal=already_vocal,
    )
    published = train_run.published_path(exp_name)
    if published.is_file():
        published.unlink()
    proc = train_run.spawn_supervisor(job)
    try:
        occupancy.adopt(
            occupancy.HOLD_TRAIN,
            exp_name,
            pid=proc.pid,
            pgid=os.getpgid(proc.pid) if proc.pid else None,
        )
    except Exception:
        pass
    try:
        return train_run.wait_supervisor(proc, exp_name, progress, total)
    finally:
        occupancy.release(occupancy.HOLD_TRAIN)


def _log_progress(log_path: Path, progress):
    def report(frac, desc=None):
        line = (desc or "").strip()
        if line:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        if progress is None:
            return
        try:
            progress(frac, desc=line)
        except Exception:
            pass

    return report


def execute_train(
    exp_name,
    dataset_files,
    epochs=None,
    progress=None,
    sample_rate=None,
    preset=None,
    already_vocal=False,
):
    require_rvc_webui()
    assets = require_train_assets()
    exp_name = "".join(
        c if c.isalnum() or c in "-_" else "_" for c in (exp_name or "").strip()
    )
    if not exp_name:
        raise ValueError("Poné un nombre para la voz.")
    if preset:
        from train_quality import train_preset

        chosen = train_preset(preset)
        if epochs is None:
            epochs = chosen.get("epochs")
        if sample_rate is None:
            sample_rate = chosen.get("sample_rate")
    total = _epochs(epochs)
    sr_hz = int(sample_rate or SR_HZ)
    if sr_hz >= 48000 and assets.get("g48") and assets.get("d48"):
        g_path = assets.get("g48")
        d_path = assets.get("d48")
        sr_hz = 48000
    else:
        g_path = assets.get("g")
        d_path = assets.get("d")
        sr_hz = 40000

    run_dir = train_run.runs_dir(exp_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"

    ensure_rvc_outputs_outside()
    _sync_assets(assets)
    _ensure_savee_absolute()
    weights_root().mkdir(parents=True, exist_ok=True)
    indices_root().mkdir(parents=True, exist_ok=True)
    exp_dir = logs_root() / exp_name
    fingerprint = _dataset_fingerprint(dataset_files)
    resume = _can_resume_features(exp_dir, dataset_files)
    py = _engine_python()
    if resume:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n[resume] features listas en {exp_dir}; no se borra.\n")
    else:
        log_path.write_text("", encoding="utf-8")
        from train_prep import prepare_for_train

        dataset_files = prepare_for_train(
            dataset_files,
            progress=_log_progress(log_path, progress),
            dereverb=bool(preset in {"calidad", "maxima", "Calidad", "Máxima"}),
            already_vocal=bool(already_vocal),
        )
        try:
            from train_prep import format_train_eta
            import audio_io

            duration = 0.0
            for item in dataset_files or []:
                path = _src_path(item)
                if path and os.path.isfile(path):
                    duration += float(audio_io.get_duration(filename=path))
            eta_line = format_train_eta(duration, total)
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(eta_line + "\n")
            if progress is not None:
                progress(0.12, desc=eta_line)
        except Exception:
            pass
        dataset_dir = _prepare_dataset(dataset_files, exp_name, sample_rate=sr_hz)
        from train_prep import discard_prep_copies

        discard_prep_copies()
        if exp_dir.exists():
            shutil.rmtree(exp_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)
        _run(
            [
                py,
                str(RVC_ROOT / "rvc" / "train" / "preprocess" / "preprocess.py"),
                str(exp_dir),
                str(dataset_dir),
                str(sr_hz),
                str(WORKERS),
                "Automatic",
                "True",
                "False",
                "0.5",
                "3.0",
                "0.3",
                "none",
            ],
            log_path,
            progress=progress,
            frac=0.1,
            desc="Cortando audios…",
        )
        _run(
            [
                py,
                str(RVC_ROOT / "rvc" / "train" / "extract" / "extract.py"),
                str(exp_dir),
                "rmvpe",
                str(WORKERS),
                "-",
                str(sr_hz),
                "custom",
                str(assets.get("hubert") or ""),
                "0",
            ],
            log_path,
            progress=progress,
            frac=0.3,
            desc="F0 y HuBERT…",
        )
        _write_fingerprint(exp_dir, fingerprint)
    if not (exp_dir / "filelist.txt").is_file():
        _write_filelist_and_config(exp_dir, sample_rate=sr_hz)
    _run(
        [
            py,
            str(RVC_ROOT / "rvc" / "train" / "train.py"),
            exp_name,
            str(SAVE_EVERY_EPOCH),
            str(total),
            str(g_path or ""),
            str(d_path or ""),
            "-",
            str(BATCH),
            str(sr_hz),
            "True",
            "True",
            "False",
            "False",
            "HiFiGAN",
            "False",
        ],
        log_path,
        progress=progress,
        frac=0.7,
        desc=f"Entrenando {total} epochs (CPU)…",
        detach=False,
        exp_name=exp_name,
        total_epochs=total,
    )
    return finish_train_publish(
        exp_name, log_path, total, progress=progress, py=py
    )
