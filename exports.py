"""Copy finished stems to a folder the user can open. No Gradio/torch."""
import os
import re
import shutil
import subprocess

from app_env import data_dir, package_dir

_ROLE_SUFFIXES = frozenset(
    {"voz", "instrumental", "unir", "rvc", "video", "acordes", "portada", "letra"}
)
_UNSAFE_NAME = re.compile(r"[^\w\s.-]+", flags=re.UNICODE)
_SPACE_RUN = re.compile(r"[\s_]+")
_VOZ_MODEL = re.compile(r"^(?P<song>.+)-voz-(?P<model>[^-]+)$", re.IGNORECASE)


def is_inside(path, root):
    try:
        path = os.path.realpath(path)
        root = os.path.realpath(root)
        return os.path.commonpath([path, root]) == root
    except (ValueError, OSError):
        return False


def exports_dir():
    path = os.path.join(os.path.expanduser("~"), "Downloads", "Audio Separator")
    os.makedirs(path, exist_ok=True)
    return os.path.realpath(path)


def song_exports_dir(song=None):
    """One folder per song under Downloads/Audio Separator/<song>/."""
    root = exports_dir()
    folder = export_stem(song) if song else ""
    if not folder or folder == "audio":
        return root
    path = os.path.join(root, folder)
    os.makedirs(path, exist_ok=True)
    return os.path.realpath(path)


def unique_path(directory, filename):
    filename = os.path.basename(str(filename or "").replace("\\", "/"))
    if not filename or filename in {".", ".."}:
        filename = "audio"
    base, ext = os.path.splitext(filename)
    dest = os.path.join(directory, filename)
    index = 1
    while os.path.exists(dest):
        index += 1
        dest = os.path.join(directory, f"{base} ({index}){ext}")
    return dest


def export_stem(path_or_name):
    """Single path segment from a file path, Gradio dict, or label."""
    raw = path_or_name
    if isinstance(raw, dict):
        raw = raw.get("orig_name") or raw.get("name") or raw.get("path") or ""
    name = os.path.splitext(os.path.basename(str(raw or "").replace("\\", "/")))[0]
    name = _SPACE_RUN.sub("-", _UNSAFE_NAME.sub("", name)).strip("-.")
    return name or "audio"


def _derived_roots():
    roots = [exports_dir()]
    try:
        home = data_dir()
        roots.extend(
            [
                os.path.join(home, "Trabajos"),
                os.path.join(home, "remix_output"),
                os.path.join(home, "rvc_output"),
                os.path.join(home, "lyric_output"),
                os.path.join(home, "downloads"),
            ]
        )
    except Exception:
        pass
    return roots


def _is_derived_path(path_or_name):
    raw = path_or_name
    if isinstance(raw, dict):
        raw = raw.get("path") or raw.get("name") or raw.get("orig_name") or ""
    path = str(raw or "")
    if not path or not os.path.isabs(path):
        return False
    return any(is_inside(path, root) for root in _derived_roots() if root)


def recover_derived_song(stem):
    """Recover <canción> from derived names like <canción>-voz-<modelo>."""
    text = str(stem or "")
    match = _VOZ_MODEL.match(text)
    if match:
        return match.group("song") or text
    parts = [part for part in text.split("-") if part]
    if len(parts) > 1 and parts[-1].lower() in _ROLE_SUFFIXES:
        parts.pop()
        return "-".join(parts) or text
    return text


def song_stem(path_or_name):
    """Song id. Original user names keep suffixes like -video."""
    stem = export_stem(path_or_name)
    recovered = recover_derived_song(stem)
    if recovered != stem and (
        _VOZ_MODEL.match(stem) or _is_derived_path(path_or_name)
    ):
        return recovered or "audio"
    return stem or "audio"


def current_song_stem(path_or_name=None):
    """Session song identity, then derived recovery, then the file stem."""
    try:
        import library

        saved = (library.get_session_meta() or {}).get("last_song_stem")
        if saved:
            return export_stem(saved)
    except Exception:
        pass
    if path_or_name:
        return song_stem(path_or_name)
    return "audio"


def export_label(*parts):
    """Download name without extension. Always one path segment."""
    chunks = []
    for part in parts:
        text = export_stem(part)
        if text:
            chunks.append(text)
    return os.path.basename("-".join(chunks) or "audio")


def _export_roots():
    home = data_dir()
    pkg = package_dir()
    return [
        os.path.join(home, "Trabajos"),
        os.path.join(home, "clean_song_output"),
        os.path.join(home, "remix_output"),
        os.path.join(home, "rvc_output"),
        os.path.join(home, "lyric_output"),
        os.path.join(home, "downloads"),
        os.path.join(home, "Voces"),
        os.path.join(pkg, "remix_output"),
        exports_dir(),
    ]


def is_exportable(path):
    if not path or not os.path.isfile(path):
        return False
    return any(is_inside(path, root) for root in _export_roots())


def copy_to_downloads(file_paths, labels, song=None):
    directory = song_exports_dir(song)
    os.makedirs(directory, exist_ok=True)
    copied = []
    for path, label in zip(file_paths, labels):
        if not is_exportable(path):
            continue
        ext = os.path.splitext(path)[1] or ".wav"
        dest = unique_path(directory, f"{label}{ext}")
        shutil.copy2(os.path.realpath(path), dest)
        copied.append(dest)
    return directory, copied


def open_exports_dir(song=None):
    root = exports_dir()
    directory = root
    stem = export_stem(song) if song else ""
    if not stem:
        try:
            stem = current_song_stem()
        except Exception:
            stem = ""
    if stem and stem != "audio":
        candidate = os.path.join(root, stem)
        if os.path.isdir(candidate):
            directory = os.path.realpath(candidate)
    opener = "open" if sys_platform_is_darwin() else "xdg-open"
    proc = subprocess.run([opener, directory], capture_output=True)
    if proc.returncode != 0:
        raise ValueError("No pude abrir la carpeta de la canción.")
    return directory


def sys_platform_is_darwin():
    import sys

    return sys.platform == "darwin"
