"""On-disk library of models and voice refs. No Hugging Face."""
import json
import os
import shutil
import time
import uuid

def running_in_app_bundle():
    from app_env import in_app_bundle

    return in_app_bundle()


def data_home():
    """AUDIO_SEPARATOR_DATA, or App Support inside .app, else package dir."""
    from app_env import data_dir

    return data_dir()


_PATHS_HOME = None
_PATHS_LOCK = __import__("threading").RLock()


def _apply_paths():
    global ROOT, PATHS, INDEX, _PATHS_HOME
    home = data_home()
    ROOT = os.path.join(home, "Voces")
    PATHS = {
        "uvr": os.path.join(ROOT, "models", "uvr"),
        "rvc": os.path.join(ROOT, "models", "rvc"),
        "rvc_voices": os.path.join(ROOT, "models", "rvc_voices"),
        "voices": os.path.join(ROOT, "voices"),
    }
    INDEX = os.path.join(ROOT, "library.json")
    _PATHS_HOME = home


def _sync_paths():
    from app_env import web_mode

    if not web_mode():
        return
    home = data_home()
    if _PATHS_HOME != home:
        with _PATHS_LOCK:
            if _PATHS_HOME != home:
                _apply_paths()


_apply_paths()


def seed_support_weights():
    """Copy bundled RVC support weights into DATA on first .app launch."""
    from app_env import data_dir, home, models_dir, web_mode

    src = os.path.join(home(), "library", "models", "rvc")
    if web_mode():
        dst = os.path.join(models_dir(), "rvc")
    else:
        dst = os.path.join(data_dir(), "Voces", "models", "rvc")
    src_mark = os.path.join(src, "hubert_base", "config.json")
    dst_mark = os.path.join(dst, "hubert_base", "config.json")
    if not os.path.isfile(src_mark):
        return
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    if os.path.isfile(dst_mark):
        return
    os.makedirs(dst, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True)


_LEGACY_TTS_DIRNAMES = frozenset({"xtts", "xtts_models", "tts_rvc_work"})


def _legacy_tts_candidates():
    """Known leftover TTS folders from older installs / clones."""
    data = data_home()
    roots = [ROOT, os.path.dirname(ROOT), data]
    try:
        from app_env import home, package_dir

        roots.extend([home(), package_dir()])
    except Exception:
        pass
    seen = set()
    for base in roots:
        if not base:
            continue
        for path in (
            os.path.join(base, "models", "xtts"),
            os.path.join(base, "xtts_models"),
            os.path.join(base, "library", "models", "xtts"),
            os.path.join(base, "library", "tts_rvc_work"),
            os.path.join(base, "Voces", "models", "xtts"),
        ):
            abs_path = os.path.abspath(path)
            if abs_path in seen:
                continue
            seen.add(abs_path)
            yield abs_path


def prune_legacy_tts_dirs():
    """Remove leftover XTTS / TTS-RVC folders so a local checkout matches the app."""
    for path in _legacy_tts_candidates():
        if os.path.basename(path) not in _LEGACY_TTS_DIRNAMES:
            continue
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)


def _scrub_xtts_index():
    if not os.path.isfile(INDEX):
        return
    try:
        with open(INDEX, encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return
    if not isinstance(data, dict):
        return
    items = data.get("items") or []
    cleaned = [
        item
        for item in items
        if isinstance(item, dict)
        and item.get("kind") != "xtts"
        and "/models/xtts/" not in str(item.get("path") or "").replace("\\", "/")
    ]
    if len(cleaned) == len(items):
        return
    data["items"] = cleaned
    _save(data)


def ensure_dirs():
    _sync_paths()
    seed_support_weights()
    prune_legacy_tts_dirs()
    for path in PATHS.values():
        os.makedirs(path, exist_ok=True)
    if not os.path.isfile(INDEX):
        _save({"items": []})
    else:
        _scrub_xtts_index()


def _save(data):
    _sync_paths()
    os.makedirs(ROOT, exist_ok=True)
    with open(INDEX, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def _load():
    _sync_paths()
    ensure_dirs()
    try:
        with open(INDEX, encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {"items": []}
        data.setdefault("items", [])
        data.setdefault("session", {})
        return data
    except Exception:
        return {"items": [], "session": {}}


def set_session_meta(**fields):
    """Persist small session keys (e.g. last YouTube video path)."""
    data = _load()
    session = data.setdefault("session", {})
    for key, value in fields.items():
        if value is None:
            session.pop(key, None)
        else:
            session[key] = value
    _save(data)
    return session


def get_session_meta():
    return dict((_load().get("session") or {}))


def register(kind, src_path, name=None):
    ensure_dirs()
    if kind not in PATHS:
        raise ValueError("Tipo de biblioteca desconocido.")
    if not src_path or not os.path.isfile(src_path):
        raise ValueError("No hay archivo para guardar en la biblioteca.")
    dest_dir = PATHS[kind]
    raw = str(name or os.path.basename(src_path)).replace("\\", "/")
    if ".." in raw or raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
        raise ValueError("Nombre de archivo inválido.")
    filename = os.path.basename(raw)
    if not filename or filename in (".", ".."):
        raise ValueError("Nombre de archivo inválido.")
    dest = os.path.join(dest_dir, filename)
    dest_abs = os.path.abspath(dest)
    dest_root = os.path.abspath(dest_dir)
    if os.path.commonpath([dest_root, dest_abs]) != dest_root:
        raise ValueError("Nombre de archivo inválido.")
    if os.path.abspath(src_path) != os.path.abspath(dest):
        shutil.copy2(src_path, dest)
    data = _load()
    items = data.setdefault("items", [])
    stem = os.path.splitext(filename)[0]
    dest_abs = os.path.abspath(dest)
    # Replace only the same destination file (pth and index share stem).
    items = [
        old
        for old in items
        if not (
            old.get("kind") == kind
            and os.path.abspath(old.get("path") or "") == dest_abs
        )
    ]
    item = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "name": stem,
        "path": dest,
        "created": int(time.time()),
    }
    items.append(item)
    data["items"] = items
    _save(data)
    return item


def _scan_dir(kind, extensions):
    ensure_dirs()
    folder = PATHS[kind]
    found = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path) and name.lower().endswith(extensions):
            found.append({"name": os.path.splitext(name)[0], "path": path, "kind": kind})
    return found


def find_index_for_model(model_path):
    if not model_path:
        return None
    base = os.path.splitext(model_path)[0]
    for candidate in (f"{base}.index", f"{base}_added.index"):
        if os.path.isfile(candidate):
            return candidate
    folder = os.path.dirname(model_path)
    stem = os.path.basename(base).lower()
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        lower = name.lower()
        if lower.endswith(".index") and stem in lower:
            return os.path.join(folder, name)
    return None


def is_installed_voice(path):
    """True when path is already Voces/<nombre>/<nombre>.pth or the legacy flat folder."""
    if not path or not os.path.isfile(path):
        return False
    root = os.path.abspath(ROOT)
    abs_path = os.path.abspath(path)
    try:
        if os.path.commonpath([root, abs_path]) != root:
            return False
    except ValueError:
        return False
    parts = os.path.relpath(abs_path, root).split(os.sep)
    if len(parts) == 3 and parts[0] == "models" and parts[1] == "rvc_voices":
        return True
    if len(parts) == 2 and os.path.splitext(parts[1])[0] == parts[0]:
        return parts[1].lower().endswith((".pth", ".pt", ".safetensors"))
    return False


def place_named(src_path, stem, suffix):
    """Copy into Voces/<stem>/<stem><suffix>. Same path is a no-op."""
    if not src_path or not os.path.isfile(src_path):
        raise ValueError("No hay archivo para guardar en la biblioteca.")
    if suffix not in (".pth", ".index"):
        raise ValueError("Nombre de archivo inválido.")
    raw = str(stem or "").replace("\\", "/").strip()
    if not raw or raw in (".", "..") or "/" in raw or ".." in raw:
        raise ValueError("Nombre de archivo inválido.")
    dest_dir = os.path.join(ROOT, raw)
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, raw + suffix)
    if os.path.abspath(src_path) != os.path.abspath(dest):
        shutil.copy2(src_path, dest)
    return dest


def place_voice_file(src_path, stem):
    """Copy a model into Voces/<stem>/<stem>.pth. Same path is a no-op."""
    return place_named(src_path, stem, ".pth")


def place_beside(model_path, src_path, suffix):
    """Copy src next to an installed model, using the model's stem."""
    if not model_path or not os.path.isfile(model_path):
        raise ValueError("No hay modelo para acompañar el índice.")
    if not src_path or not os.path.isfile(src_path):
        raise ValueError("No hay archivo para guardar en la biblioteca.")
    if suffix not in (".index", ".pth"):
        raise ValueError("Nombre de archivo inválido.")
    stem = os.path.splitext(os.path.basename(model_path))[0]
    if not stem or stem in (".", "..") or "/" in stem or ".." in stem:
        raise ValueError("Nombre de archivo inválido.")
    dest = os.path.join(os.path.dirname(os.path.abspath(model_path)), stem + suffix)
    if os.path.abspath(src_path) != os.path.abspath(dest):
        shutil.copy2(src_path, dest)
    return dest


def list_rvc_voices():
    items = _scan_dir("rvc_voices", (".pth", ".pt", ".safetensors"))
    by_name = {item["name"]: item for item in items}
    if os.path.isdir(ROOT):
        for name in sorted(os.listdir(ROOT)):
            if name == "models" or name.startswith("."):
                continue
            path = os.path.join(ROOT, name, f"{name}.pth")
            if os.path.isfile(path):
                by_name[name] = {"name": name, "path": path, "kind": "rvc_voices"}
    found = [by_name[name] for name in sorted(by_name)]
    for item in found:
        item["index"] = find_index_for_model(item["path"])
        meta = inspect_voice_model(item["path"])
        item["sr"] = meta.get("sr")
        item["version"] = meta.get("version")
        item["f0"] = meta.get("f0")
    return found


def list_voices():
    return _scan_dir("voices", (".wav", ".mp3", ".flac", ".m4a"))


_RECENT_EXTS = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
}


def recent_media(limit=12):
    """Newest local audio/video the train tab can pick without a new upload."""
    found = {}

    def add(path, label=None):
        if not path or not os.path.isfile(path):
            return
        if os.path.splitext(path)[1].lower() not in _RECENT_EXTS:
            return
        abspath = os.path.abspath(path)
        try:
            mtime = os.path.getmtime(abspath)
        except OSError:
            return
        found[abspath] = (mtime, label or os.path.basename(abspath))

    meta = get_session_meta()
    for key, prefix in (
        ("last_vocal_path", "Voz separada"),
        ("last_audio_path", "Último audio"),
        ("last_video_path", "Último video"),
    ):
        path = meta.get(key)
        if path:
            add(path, f"{prefix}: {os.path.basename(path)}")
    downloads = os.path.join(data_home(), "downloads")
    if os.path.isdir(downloads):
        for name in os.listdir(downloads):
            add(os.path.join(downloads, name))
    voices = PATHS.get("voices")
    if voices and os.path.isdir(voices):
        for name in os.listdir(voices):
            add(os.path.join(voices, name), f"Biblioteca: {name}")
    ranked = sorted(found.items(), key=lambda item: item[1][0], reverse=True)
    return [(label, path) for path, (_mtime, label) in ranked[:limit]]


def inspect_voice_model(path):
    """Sample rate / version from an RVC .pth without executing pickle code."""
    info = {"path": path, "sr": None, "version": None, "f0": None, "epoch": None}
    if not path or not os.path.isfile(path):
        return info
    try:
        import torch

        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        except Exception:
            return info
        if isinstance(ckpt, dict):
            info["sr"] = ckpt.get("sr") or ckpt.get("sample_rate")
            info["version"] = ckpt.get("version")
            info["f0"] = ckpt.get("f0")
            info["epoch"] = ckpt.get("epoch")
            config = ckpt.get("config")
            if info["sr"] is None and isinstance(config, (list, tuple)) and config:
                info["sr"] = config[-1]
    except Exception:
        return info
    return info


def format_voice_label(item):
    label = item.get("name") or os.path.splitext(os.path.basename(item.get("path") or ""))[0]
    bits = []
    if item.get("index"):
        bits.append("+index")
    sr = item.get("sr")
    version = item.get("version")
    if sr:
        try:
            bits.append(f"{int(sr) // 1000}k")
        except (TypeError, ValueError):
            bits.append(str(sr))
    if version:
        bits.append(str(version))
    if bits:
        return f"{label} ({', '.join(bits)})"
    return label


def dropdown_choices(items):
    labeled = []
    for item in items:
        labeled.append((format_voice_label(item), item["path"]))
    return labeled


def _safe_stem(name):
    raw = str(name or "").replace("\\", "/").strip()
    if not raw or raw in (".", "..") or "/" in raw or ".." in raw:
        raise ValueError("Nombre de archivo inválido.")
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)
    if not cleaned:
        raise ValueError("Nombre de archivo inválido.")
    return cleaned


def rename_voice(model_path, new_name):
    if not is_installed_voice(model_path):
        raise ValueError("Esa voz no está en la biblioteca.")
    dest_stem = _safe_stem(new_name)
    src_dir = os.path.dirname(os.path.abspath(model_path))
    dest_dir = os.path.join(ROOT, dest_stem)
    if os.path.abspath(src_dir) == os.path.abspath(dest_dir):
        return model_path
    if os.path.exists(dest_dir):
        raise ValueError(f"Ya existe una voz llamada {dest_stem}.")
    os.rename(src_dir, dest_dir)
    old_stem = os.path.splitext(os.path.basename(model_path))[0]
    for suffix in (".pth", ".index", ".preset.json"):
        src = os.path.join(dest_dir, old_stem + suffix)
        dest = os.path.join(dest_dir, dest_stem + suffix)
        if os.path.isfile(src) and src != dest:
            os.rename(src, dest)
    return os.path.join(dest_dir, dest_stem + ".pth")


def delete_voice(model_path):
    if not is_installed_voice(model_path):
        raise ValueError("Esa voz no está en la biblioteca.")
    folder = os.path.dirname(os.path.abspath(model_path))
    root = os.path.abspath(ROOT)
    if os.path.commonpath([root, folder]) != root:
        raise ValueError("Nombre de archivo inválido.")
    if os.path.basename(folder) == "models":
        os.remove(model_path)
        index = find_index_for_model(model_path)
        if index and os.path.isfile(index):
            os.remove(index)
        return True
    shutil.rmtree(folder, ignore_errors=True)
    return True


def import_voice_archive(archive_path, stem=None):
    """Import .pth/.index from a zip. Rejects path escape."""
    import zipfile

    if not archive_path or not os.path.isfile(archive_path):
        raise ValueError("Falta el zip del modelo.")
    tmp = os.path.join(ROOT, ".import_" + uuid.uuid4().hex[:8])
    os.makedirs(tmp, exist_ok=True)
    try:
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                if name.endswith("/") or name.startswith("__"):
                    continue
                base = os.path.basename(name)
                if ".." in name or name.startswith("/"):
                    raise ValueError("El zip tiene rutas inválidas.")
                if not base.lower().endswith((".pth", ".pt", ".index")):
                    continue
                target = os.path.join(tmp, base)
                with zf.open(info) as src, open(target, "wb") as dest:
                    shutil.copyfileobj(src, dest)
        pths = [
            os.path.join(tmp, name)
            for name in os.listdir(tmp)
            if name.lower().endswith((".pth", ".pt"))
        ]
        if not pths:
            raise ValueError("El zip no trae un .pth de voz.")
        pth = pths[0]
        voice_stem = _safe_stem(stem or os.path.splitext(os.path.basename(pth))[0])
        placed = place_voice_file(pth, voice_stem)
        indexes = [
            os.path.join(tmp, name)
            for name in os.listdir(tmp)
            if name.lower().endswith(".index")
        ]
        if indexes:
            place_beside(placed, indexes[0], ".index")
        return placed
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def import_voice_url(url, stem=None):
    """Download a user-provided .pth/.index/.zip. Not used mid Convertir."""
    import urllib.request
    from urllib.parse import urlparse

    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("La URL tiene que ser http o https.")
    suffix = os.path.splitext(parsed.path)[1].lower() or ".pth"
    if suffix not in {".pth", ".pt", ".index", ".zip"}:
        raise ValueError("La URL tiene que apuntar a .pth, .index o .zip.")
    dest_dir = os.path.join(ROOT, ".downloads")
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, "voice" + suffix)
    request = urllib.request.Request(raw, headers={"User-Agent": "AudioSeparator"})
    with urllib.request.urlopen(request, timeout=120) as response, open(dest, "wb") as handle:
        shutil.copyfileobj(response, handle)
    if os.path.getsize(dest) <= 0:
        raise ValueError("La descarga vino vacía.")
    if suffix == ".zip":
        return import_voice_archive(dest, stem=stem)
    if suffix == ".index":
        name = _safe_stem(stem or os.path.splitext(os.path.basename(parsed.path))[0])
        return place_named(dest, name, ".index")
    name = _safe_stem(stem or os.path.splitext(os.path.basename(parsed.path))[0])
    return place_voice_file(dest, name)


def rvc_support_dir():
    from app_env import models_dir, web_mode

    if web_mode():
        path = os.path.join(models_dir(), "rvc")
        os.makedirs(path, exist_ok=True)
        return path
    ensure_dirs()
    return PATHS["rvc"]


def uvr_dir():
    ensure_dirs()
    from app_env import models_dir, web_mode

    if web_mode():
        writable = os.path.join(models_dir(), "uvr")
        os.makedirs(writable, exist_ok=True)
        return writable
    from app_env import data_dir

    writable = os.path.join(data_dir(), "mdx_models")
    os.makedirs(writable, exist_ok=True)
    return writable
