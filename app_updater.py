"""Check and apply Audio Separator updates from GitHub main.

Git checkouts fast-forward with git. Standalone .app bundles copy only
application code from the main tarball and leave models, venvs, and user
data untouched.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from bundle_py import BUNDLE_PY

GITHUB_REPO = "lucastomasi/audio-separator"
COMMITS_URL = f"https://api.github.com/repos/{GITHUB_REPO}/commits/main"
TARBALL_URL = f"https://github.com/{GITHUB_REPO}/archive/refs/heads/main.tar.gz"
USER_AGENT = "AudioSeparator-Updater"
CHECK_TIMEOUT = 8
DOWNLOAD_TIMEOUT = 60
MARKER_NAME = ".installed_commit"
TEMP_PREFIX = "audio-separator-update-"

MSG_NETWORK = "No hay red o GitHub no respondió. Probá de nuevo más tarde."
MSG_UNSAFE = "El paquete de actualización no es seguro. No se copió nada."
MSG_READONLY = (
    "No hay permiso de escritura en la carpeta de la app. "
    "No se actualizó nada."
)
MSG_DIRTY = "Hay cambios locales sin commitear. No se actualizó nada."
MSG_RESTART = "Cerrá y volvé a abrir la app para aplicar los cambios."
MSG_CURRENT = "La app está al día."
MSG_AVAILABLE = "Hay una actualización disponible."

_CODE_FILES = frozenset(BUNDLE_PY) | {
    "ui.css",
    "ui.js",
    "convert_rvc.sh",
    "requirements-macos.txt",
    "requirements-vc.txt",
    "requirements-ace.txt",
    "requirements-omni.txt",
    "requirements.txt",
    "requirements-linux.txt",
    "test.mp3",
    "NOTICE.md",
    "LICENSE",
}
_CODE_DIRS = ("pwa/", "scripts/", "third_party/vc/", "third_party/ace/", "third_party/omnivoice/")
_PRESERVE_PREFIXES = (
    "mdx_models/",
    "library/",
    "venv/",
    "venv-vc/",
    ".git/",
    "rvc_models/",
    "__pycache__/",
)
_WEIGHT_SUFFIXES = (
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".ckpt",
    ".index",
    ".zip",
)


class UpdateError(ValueError):
    """User-facing updater failure. Message is Spanish."""


def app_root() -> str:
    from app_env import package_dir

    return package_dir()


def is_standalone_bundle(root: str | None = None) -> bool:
    path = os.path.abspath(root or app_root()).replace("\\", "/")
    return ".app/Contents/Resources" in path


def is_git_checkout(root: str | None = None) -> bool:
    path = Path(root or app_root())
    git_dir = path / ".git"
    return git_dir.exists()


def install_kind(root: str | None = None) -> str:
    path = root or app_root()
    if is_standalone_bundle(path):
        return "bundle"
    if is_git_checkout(path):
        return "git"
    if _read_marker(path):
        return "bundle"
    return "unknown"


def _read_marker_file(path: str) -> str | None:
    try:
        text = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    token = text.split()[0].strip()
    return token or None


def _read_marker(root: str) -> str | None:
    found = _read_marker_file(os.path.join(root, MARKER_NAME))
    if found:
        return found
    try:
        from app_env import data_dir

        return _read_marker_file(os.path.join(data_dir(), MARKER_NAME))
    except Exception:
        return None


def _git(root: str, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def installed_commit(root: str | None = None) -> str | None:
    path = root or app_root()
    kind = install_kind(path)
    if kind == "git":
        result = _git(path, "rev-parse", "HEAD")
        if result.returncode == 0:
            sha = (result.stdout or "").strip()
            return sha or None
        return None
    return _read_marker(path)


def current_version_text(root: str | None = None) -> str:
    sha = installed_commit(root)
    if not sha:
        return "Versión instalada: desconocida."
    short = sha[:7]
    kind = install_kind(root)
    if kind == "git":
        where = "copia de desarrollo"
    elif kind == "bundle":
        where = "app instalada"
    else:
        where = "esta copia"
    return f"Versión instalada: `{short}` ({where})."


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )


def _urlopen(url: str, timeout: int):
    return urllib.request.urlopen(_request(url), timeout=timeout)


def _sha_equal(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    a = left.strip().lower()
    b = right.strip().lower()
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return len(shorter) >= 7 and longer.startswith(shorter)


def _result(
    *,
    ok: bool,
    message: str,
    available: bool = False,
    current: str | None = None,
    remote: str | None = None,
    summary: str = "",
    date: str = "",
    needs_restart: bool = False,
) -> dict:
    return {
        "ok": ok,
        "available": available,
        "current": current,
        "remote": remote,
        "summary": summary,
        "date": date,
        "message": message,
        "needs_restart": needs_restart,
    }


def fetch_remote_commit() -> dict:
    try:
        with _urlopen(COMMITS_URL, CHECK_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError):
        raise UpdateError(MSG_NETWORK) from None
    sha = str(payload.get("sha") or "").strip()
    commit = payload.get("commit") or {}
    message = str(commit.get("message") or "").strip().splitlines()
    summary = message[0] if message else ""
    author = commit.get("author") or {}
    committer = commit.get("committer") or {}
    date = str(author.get("date") or committer.get("date") or "").strip()
    if not sha:
        raise UpdateError(MSG_NETWORK)
    return {"sha": sha, "summary": summary, "date": date}


def check_for_updates(root: str | None = None) -> dict:
    path = root or app_root()
    current = installed_commit(path)
    try:
        remote = fetch_remote_commit()
    except UpdateError as exc:
        return _result(ok=False, message=str(exc), current=current)
    available = not _sha_equal(current, remote["sha"])
    if available:
        detail = MSG_AVAILABLE
        if remote["summary"]:
            detail = f"{MSG_AVAILABLE} {remote['summary']}"
    else:
        detail = MSG_CURRENT
    return _result(
        ok=True,
        message=detail,
        available=available,
        current=current,
        remote=remote["sha"],
        summary=remote["summary"],
        date=remote["date"],
    )


def _writable(path: str) -> bool:
    from app_env import path_is_writable

    if not path_is_writable(path):
        return False
    probe = os.path.join(path, ".update-write-probe")
    try:
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe)
        return True
    except OSError:
        try:
            os.remove(probe)
        except OSError:
            pass
        return False


def _posix(name: str) -> str:
    return name.replace("\\", "/")


def _is_within(root: str, candidate: str) -> bool:
    root_abs = os.path.abspath(root)
    cand_abs = os.path.abspath(candidate)
    try:
        return os.path.commonpath([root_abs, cand_abs]) == root_abs
    except ValueError:
        return False


def tar_member_is_safe(member: tarfile.TarInfo, dest_root: str) -> bool:
    name = _posix(member.name)
    if not name or name.startswith("/") or name.startswith("~"):
        return False
    if os.path.isabs(name):
        return False
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        return False
    target = os.path.normpath(os.path.join(dest_root, name))
    if not _is_within(dest_root, target):
        return False
    if member.issym() or member.islnk():
        link = _posix(member.linkname or "")
        if not link or os.path.isabs(link) or link.startswith("/"):
            return False
        link_parts = [part for part in link.split("/") if part not in ("", ".")]
        if any(part == ".." for part in link_parts):
            return False
        if member.issym():
            resolved = os.path.normpath(os.path.join(os.path.dirname(target), link))
        else:
            resolved = os.path.normpath(os.path.join(dest_root, link))
        if not _is_within(dest_root, resolved):
            return False
    if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
        return False
    return True


def validate_tarball(tar: tarfile.TarFile, dest_root: str) -> None:
    for member in tar.getmembers():
        if not tar_member_is_safe(member, dest_root):
            raise UpdateError(MSG_UNSAFE)


def _strip_archive_prefix(name: str) -> str:
    posix = _posix(name).lstrip("./")
    parts = [part for part in posix.split("/") if part]
    if not parts:
        return ""
    if parts[0].startswith("audio-separator-"):
        return "/".join(parts[1:])
    return "/".join(parts)


def _is_preserved(rel: str) -> bool:
    posix = _posix(rel)
    if posix == MARKER_NAME:
        return False
    for prefix in _PRESERVE_PREFIXES:
        if posix == prefix.rstrip("/") or posix.startswith(prefix):
            return True
    lowered = posix.lower()
    return any(lowered.endswith(suffix) for suffix in _WEIGHT_SUFFIXES)


def _is_code_path(rel: str) -> bool:
    posix = _posix(rel)
    if not posix or posix.endswith("/"):
        return False
    if _is_preserved(posix):
        return False
    if posix in _CODE_FILES:
        return True
    return any(posix.startswith(prefix) for prefix in _CODE_DIRS)


def _copy_code_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_symlink():
        return
    tmp = dest.with_name(dest.name + ".update-tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _write_marker(root: str, sha: str) -> None:
    marker = os.path.join(root, MARKER_NAME)
    try:
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write(sha.strip() + "\n")
        return
    except OSError:
        pass
    from app_env import data_dir

    with open(os.path.join(data_dir(), MARKER_NAME), "w", encoding="utf-8") as handle:
        handle.write(sha.strip() + "\n")


def _download_tarball(dest_file: str) -> None:
    try:
        with _urlopen(TARBALL_URL, DOWNLOAD_TIMEOUT) as response, open(
            dest_file, "wb"
        ) as handle:
            while True:
                chunk = response.read(1024 * 64)
                if not chunk:
                    break
                handle.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError):
        raise UpdateError(MSG_NETWORK) from None
    if not os.path.isfile(dest_file) or os.path.getsize(dest_file) <= 0:
        raise UpdateError(MSG_NETWORK)


def _apply_git(root: str) -> dict:
    current = installed_commit(root)
    if not _writable(root):
        return _result(ok=False, message=MSG_READONLY, current=current)
    status = _git(root, "status", "--porcelain")
    if status.returncode != 0:
        return _result(
            ok=False,
            message="No se pudo leer el estado de git. No se actualizó nada.",
            current=current,
        )
    if (status.stdout or "").strip():
        return _result(ok=False, message=MSG_DIRTY, current=current)
    fetch = _git(root, "fetch", "origin", timeout=60)
    if fetch.returncode != 0:
        return _result(ok=False, message=MSG_NETWORK, current=current)
    pull = _git(root, "pull", "--ff-only", "origin", "main", timeout=60)
    if pull.returncode != 0:
        return _result(
            ok=False,
            message="No se pudo actualizar con git. No se pisó ningún archivo local.",
            current=current,
        )
    new_sha = installed_commit(root)
    if _sha_equal(current, new_sha):
        return _result(
            ok=True,
            message=MSG_CURRENT,
            current=new_sha,
            remote=new_sha,
        )
    return _result(
        ok=True,
        message=f"App actualizada. {MSG_RESTART}",
        current=new_sha,
        remote=new_sha,
        needs_restart=True,
    )


def _apply_bundle(root: str) -> dict:
    current = installed_commit(root)
    if not _writable(root):
        return _result(ok=False, message=MSG_READONLY, current=current)
    try:
        remote = fetch_remote_commit()
    except UpdateError as exc:
        return _result(ok=False, message=str(exc), current=current)
    if _sha_equal(current, remote["sha"]):
        return _result(
            ok=True,
            message=MSG_CURRENT,
            current=current,
            remote=remote["sha"],
            summary=remote["summary"],
            date=remote["date"],
        )

    tmp_dir = tempfile.mkdtemp(prefix=TEMP_PREFIX)
    tar_path = os.path.join(tmp_dir, "main.tar.gz")
    extract_dir = os.path.join(tmp_dir, "extract")
    try:
        os.makedirs(extract_dir, exist_ok=True)
        _download_tarball(tar_path)
        try:
            with tarfile.open(tar_path, "r:gz") as tar:
                validate_tarball(tar, extract_dir)
                try:
                    tar.extractall(extract_dir, filter="data")
                except TypeError:
                    tar.extractall(extract_dir)
        except UpdateError:
            raise
        except (tarfile.TarError, OSError):
            raise UpdateError(MSG_UNSAFE) from None

        source_root = Path(extract_dir)
        children = [path for path in source_root.iterdir()]
        if len(children) == 1 and children[0].is_dir():
            source_root = children[0]

        copied = 0
        for dirpath, dirnames, filenames in os.walk(source_root):
            dirnames[:] = [
                name
                for name in dirnames
                if name not in {".git", "__pycache__", "mdx_models", "library", "venv", "venv-vc"}
            ]
            for filename in filenames:
                src = Path(dirpath) / filename
                if src.is_symlink():
                    continue
                rel = os.path.relpath(src, source_root).replace("\\", "/")
                if not _is_code_path(rel):
                    continue
                dest = Path(root) / rel
                if dest.is_symlink():
                    continue
                _copy_code_file(src, dest)
                copied += 1
        if copied <= 0:
            raise UpdateError("El paquete no trajo archivos de la app. No se copió nada.")
        _write_marker(root, remote["sha"])
        return _result(
            ok=True,
            message=f"App actualizada. {MSG_RESTART}",
            available=False,
            current=remote["sha"],
            remote=remote["sha"],
            summary=remote["summary"],
            date=remote["date"],
            needs_restart=True,
        )
    except UpdateError as exc:
        return _result(ok=False, message=str(exc), current=current, remote=remote["sha"])
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def apply_update(root: str | None = None) -> dict:
    path = root or app_root()
    kind = install_kind(path)
    if kind == "git":
        return _apply_git(path)
    if kind == "bundle":
        return _apply_bundle(path)
    if is_git_checkout(path):
        return _apply_git(path)
    return _apply_bundle(path)
