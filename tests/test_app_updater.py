"""Updater: version detection, GitHub check, git pull, safe standalone copy."""
from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.error import URLError

import app_updater


ROOT = Path(__file__).resolve().parents[1]
REMOTE_SHA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
LOCAL_SHA = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
COMMIT_MSG = "Agregar botón de actualizaciones"
COMMIT_DATE = "2026-12-25T12:00:00Z"


def _git(cwd, *args, check=True):
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"] = "Tester"
    env["GIT_AUTHOR_EMAIL"] = "tester@example.com"
    env["GIT_COMMITTER_NAME"] = "Tester"
    env["GIT_COMMITTER_EMAIL"] = "tester@example.com"
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
        env=env,
    )


def _init_repo(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    (path / "app.py").write_text("print('old')\n", encoding="utf-8")
    _git(path, "add", "app.py")
    _git(path, "commit", "-m", "inicial")
    return _git(path, "rev-parse", "HEAD").stdout.strip()


def _github_commit_payload(sha=REMOTE_SHA, message=COMMIT_MSG, date=COMMIT_DATE):
    return {
        "sha": sha,
        "commit": {
            "message": message,
            "author": {"date": date},
            "committer": {"date": date},
        },
    }


class _FakeResponse:
    def __init__(self, payload: bytes, status=200):
        self._payload = payload
        self.status = status
        self.headers = {"Content-Type": "application/json"}

    def read(self, size=-1):
        if size is None or size < 0:
            data = self._payload
            self._payload = b""
            return data
        data = self._payload[:size]
        self._payload = self._payload[size:]
        return data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _urlopen_for_commit(payload=None, error=None):
    body = json.dumps(payload or _github_commit_payload()).encode("utf-8")

    def _open(request, timeout=None):
        if error:
            raise error
        url = request.full_url if hasattr(request, "full_url") else str(request)
        if "api.github.com" in url:
            return _FakeResponse(body)
        raise AssertionError(f"unexpected url {url}")

    return _open


def _add_bytes(tar: tarfile.TarFile, name: str, data: bytes, mode=0o644):
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    info.mode = mode
    tar.addfile(info, io.BytesIO(data))


def _add_symlink(tar: tarfile.TarFile, name: str, target: str):
    info = tarfile.TarInfo(name=name)
    info.type = tarfile.SYMTYPE
    info.linkname = target
    tar.addfile(info)


def _write_tarball(path: Path, members):
    with tarfile.open(path, "w:gz") as tar:
        for member in members:
            kind = member[0]
            if kind == "file":
                _add_bytes(tar, member[1], member[2])
            elif kind == "symlink":
                _add_symlink(tar, member[1], member[2])
            else:
                raise AssertionError(kind)


def _standalone_tree(base: Path) -> Path:
    app = base / "Audio Separator.app" / "Contents" / "Resources" / "app"
    app.mkdir(parents=True)
    (app / "app.py").write_text("print('installed')\n", encoding="utf-8")
    (app / "ui.css").write_text("/* old */\n", encoding="utf-8")
    (app / ".installed_commit").write_text(LOCAL_SHA + "\n", encoding="utf-8")
    (app / "mdx_models").mkdir()
    (app / "mdx_models" / "UVR-MDX-NET-Voc_FT.onnx").write_bytes(b"onnx-keep")
    (app / "library" / "models" / "rvc").mkdir(parents=True)
    (app / "library" / "models" / "rvc" / "rmvpe.pt").write_bytes(b"rmvpe-keep")
    (app / "library" / "voices").mkdir(parents=True)
    (app / "library" / "voices" / "mia.pth").write_bytes(b"voice-keep")
    venv = app.parent / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("keep-venv\n", encoding="utf-8")
    venv_vc = app.parent / "venv-vc"
    venv_vc.mkdir()
    (venv_vc / "marker").write_text("keep-vc\n", encoding="utf-8")
    pred = app / "third_party" / "vc" / "rvc" / "models" / "predictors"
    pred.mkdir(parents=True)
    weight = app / "library" / "models" / "rvc" / "rmvpe.pt"
    (pred / "rmvpe.pt").symlink_to(os.path.relpath(weight, pred))
    (app / "third_party" / "vc" / "infer_cli.py").write_text("old-vc\n", encoding="utf-8")
    (app / "pwa").mkdir()
    (app / "pwa" / "sw.js").write_text("old-sw\n", encoding="utf-8")
    (app / "scripts").mkdir()
    (app / "scripts" / "macos_launcher.sh").write_text("old-launch\n", encoding="utf-8")
    return app


class InstalledCommitTests(unittest.TestCase):
    def test_git_checkout_reads_head(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name) / "repo"
        sha = _init_repo(repo)
        with mock.patch.object(app_updater, "app_root", return_value=str(repo)):
            self.assertEqual(app_updater.install_kind(str(repo)), "git")
            self.assertEqual(app_updater.installed_commit(str(repo)), sha)

    def test_bundle_reads_marker_next_to_code(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = _standalone_tree(Path(tmp.name))
        self.assertTrue(app_updater.is_standalone_bundle(str(app)))
        self.assertEqual(app_updater.install_kind(str(app)), "bundle")
        self.assertEqual(app_updater.installed_commit(str(app)), LOCAL_SHA)

    def test_bundle_reads_marker_from_data_dir(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = _standalone_tree(Path(tmp.name))
        (app / ".installed_commit").unlink()
        data = Path(tmp.name) / "data"
        data.mkdir()
        (data / ".installed_commit").write_text(LOCAL_SHA + "\n", encoding="utf-8")
        with mock.patch("app_env.data_dir", return_value=str(data)):
            self.assertEqual(app_updater.installed_commit(str(app)), LOCAL_SHA)


class CheckForUpdatesTests(unittest.TestCase):
    def test_detects_newer_remote_commit(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = _standalone_tree(Path(tmp.name))
        seen = {}

        def _open(request, timeout=None):
            seen["url"] = request.full_url
            seen["ua"] = request.get_header("User-agent") or request.get_header(
                "User-Agent"
            )
            seen["timeout"] = timeout
            return _FakeResponse(json.dumps(_github_commit_payload()).encode("utf-8"))

        with mock.patch("urllib.request.urlopen", side_effect=_open):
            result = app_updater.check_for_updates(str(app))
        self.assertTrue(result["ok"])
        self.assertTrue(result["available"])
        self.assertEqual(result["current"], LOCAL_SHA)
        self.assertEqual(result["remote"], REMOTE_SHA)
        self.assertIn(COMMIT_MSG, result["summary"])
        self.assertEqual(result["date"], COMMIT_DATE)
        self.assertIn("api.github.com/repos/lucastomasi/audio-separator/commits/main", seen["url"])
        self.assertTrue(seen["ua"])
        self.assertIn("AudioSeparator", seen["ua"])
        self.assertIsNotNone(seen["timeout"])
        self.assertLessEqual(seen["timeout"], 15)
        self.assertIn("actualización", result["message"].lower())

    def test_reports_up_to_date_when_sha_matches(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = _standalone_tree(Path(tmp.name))
        payload = _github_commit_payload(sha=LOCAL_SHA)
        with mock.patch(
            "urllib.request.urlopen", side_effect=_urlopen_for_commit(payload)
        ):
            result = app_updater.check_for_updates(str(app))
        self.assertTrue(result["ok"])
        self.assertFalse(result["available"])
        self.assertIn("día", result["message"].lower())

    def test_network_error_is_spanish(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = _standalone_tree(Path(tmp.name))
        with mock.patch(
            "urllib.request.urlopen",
            side_effect=_urlopen_for_commit(error=URLError("offline")),
        ):
            result = app_updater.check_for_updates(str(app))
        self.assertFalse(result["ok"])
        self.assertFalse(result["available"])
        self.assertIn("red", result["message"].lower())
        self.assertNotIn("URLError", result["message"])
        self.assertNotIn("offline", result["message"])


class GitApplyTests(unittest.TestCase):
    def test_clean_repo_fast_forwards_main(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        origin = base / "origin.git"
        origin.mkdir()
        _git(origin, "init", "--bare", "-b", "main")
        seed = base / "seed"
        _init_repo(seed)
        _git(seed, "remote", "add", "origin", str(origin))
        _git(seed, "push", "-u", "origin", "main")
        clone = base / "clone"
        _git(base, "clone", str(origin), str(clone))
        (seed / "app.py").write_text("print('new')\n", encoding="utf-8")
        _git(seed, "add", "app.py")
        _git(seed, "commit", "-m", "nueva")
        _git(seed, "push", "origin", "main")
        new_sha = _git(seed, "rev-parse", "HEAD").stdout.strip()
        result = app_updater.apply_update(str(clone))
        self.assertTrue(result["ok"], result)
        self.assertEqual((clone / "app.py").read_text(encoding="utf-8"), "print('new')\n")
        self.assertEqual(_git(clone, "rev-parse", "HEAD").stdout.strip(), new_sha)
        self.assertTrue(result["needs_restart"])
        self.assertIn("cerr", result["message"].lower())
        self.assertIn("abr", result["message"].lower())

    def test_dirty_tree_aborts_without_overwrite(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        origin = base / "origin.git"
        origin.mkdir()
        _git(origin, "init", "--bare", "-b", "main")
        seed = base / "seed"
        sha = _init_repo(seed)
        _git(seed, "remote", "add", "origin", str(origin))
        _git(seed, "push", "-u", "origin", "main")
        clone = base / "clone"
        _git(base, "clone", str(origin), str(clone))
        (clone / "app.py").write_text("print('local-change')\n", encoding="utf-8")
        (seed / "app.py").write_text("print('remote')\n", encoding="utf-8")
        _git(seed, "add", "app.py")
        _git(seed, "commit", "-m", "remoto")
        _git(seed, "push", "origin", "main")
        result = app_updater.apply_update(str(clone))
        self.assertFalse(result["ok"])
        self.assertIn("cambios locales", result["message"].lower())
        self.assertEqual(
            (clone / "app.py").read_text(encoding="utf-8"), "print('local-change')\n"
        )
        self.assertEqual(_git(clone, "rev-parse", "HEAD").stdout.strip(), sha)


class BundleApplyTests(unittest.TestCase):
    def _serve_tarball(self, tar_path: Path, commit_payload=None):
        payload = json.dumps(commit_payload or _github_commit_payload()).encode("utf-8")
        blob = tar_path.read_bytes()

        def _open(request, timeout=None):
            url = request.full_url if hasattr(request, "full_url") else str(request)
            if "api.github.com" in url:
                return _FakeResponse(payload)
            if url.endswith("main.tar.gz") or "archive/refs/heads/main" in url:
                return _FakeResponse(blob)
            raise AssertionError(url)

        return _open

    def test_copies_code_and_preserves_models_venvs_and_symlinks(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        app = _standalone_tree(base)
        tar_path = base / "main.tar.gz"
        prefix = "audio-separator-main/"
        _write_tarball(
            tar_path,
            [
                ("file", prefix + "app.py", b"print('updated')\n"),
                ("file", prefix + "app_updater.py", b"# updater\n"),
                ("file", prefix + "ui.css", b"/* new */\n"),
                ("file", prefix + "pwa/sw.js", b"new-sw\n"),
                ("file", prefix + "scripts/macos_launcher.sh", b"new-launch\n"),
                ("file", prefix + "third_party/vc/infer_cli.py", b"new-vc\n"),
                ("file", prefix + "mdx_models/UVR-MDX-NET-Voc_FT.onnx", b"onnx-evil"),
                ("file", prefix + "library/models/rvc/rmvpe.pt", b"rmvpe-evil"),
                ("file", prefix + "library/voices/mia.pth", b"voice-evil"),
                ("file", prefix + "venv/bin/python", b"evil-venv\n"),
                (
                    "file",
                    prefix + "third_party/vc/rvc/models/predictors/rmvpe.pt",
                    b"overwrite-link",
                ),
            ],
        )
        with mock.patch(
            "urllib.request.urlopen", side_effect=self._serve_tarball(tar_path)
        ):
            result = app_updater.apply_update(str(app))
        self.assertTrue(result["ok"], result)
        self.assertEqual((app / "app.py").read_text(encoding="utf-8"), "print('updated')\n")
        self.assertEqual((app / "ui.css").read_text(encoding="utf-8"), "/* new */\n")
        self.assertEqual((app / "pwa" / "sw.js").read_text(encoding="utf-8"), "new-sw\n")
        self.assertEqual(
            (app / "scripts" / "macos_launcher.sh").read_text(encoding="utf-8"),
            "new-launch\n",
        )
        self.assertEqual(
            (app / "third_party" / "vc" / "infer_cli.py").read_text(encoding="utf-8"),
            "new-vc\n",
        )
        self.assertEqual(
            (app / "mdx_models" / "UVR-MDX-NET-Voc_FT.onnx").read_bytes(), b"onnx-keep"
        )
        self.assertEqual(
            (app / "library" / "models" / "rvc" / "rmvpe.pt").read_bytes(), b"rmvpe-keep"
        )
        self.assertEqual(
            (app / "library" / "voices" / "mia.pth").read_bytes(), b"voice-keep"
        )
        self.assertEqual(
            (app.parent / "venv" / "bin" / "python").read_text(encoding="utf-8"),
            "keep-venv\n",
        )
        self.assertEqual(
            (app.parent / "venv-vc" / "marker").read_text(encoding="utf-8"), "keep-vc\n"
        )
        link = app / "third_party" / "vc" / "rvc" / "models" / "predictors" / "rmvpe.pt"
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.read_bytes(), b"rmvpe-keep")
        self.assertEqual(
            (app / ".installed_commit").read_text(encoding="utf-8").strip(), REMOTE_SHA
        )
        self.assertTrue(result["needs_restart"])
        self.assertIn("cerr", result["message"].lower())

    def test_rejects_parent_path_traversal(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        app = _standalone_tree(base)
        outside = base / "outside.txt"
        tar_path = base / "evil.tar.gz"
        _write_tarball(
            tar_path,
            [
                ("file", "audio-separator-main/app.py", b"print('updated')\n"),
                ("file", "audio-separator-main/../../outside.txt", b"pwned"),
            ],
        )
        with mock.patch(
            "urllib.request.urlopen", side_effect=self._serve_tarball(tar_path)
        ):
            result = app_updater.apply_update(str(app))
        self.assertFalse(result["ok"])
        self.assertFalse(outside.exists())
        self.assertEqual(
            (app / "app.py").read_text(encoding="utf-8"), "print('installed')\n"
        )
        self.assertIn("segur", result["message"].lower())

    def test_rejects_absolute_member_path(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        app = _standalone_tree(base)
        tar_path = base / "abs.tar.gz"
        _write_tarball(
            tar_path,
            [
                ("file", "/tmp/audio-separator-pwned.txt", b"pwned"),
            ],
        )
        with mock.patch(
            "urllib.request.urlopen", side_effect=self._serve_tarball(tar_path)
        ):
            result = app_updater.apply_update(str(app))
        self.assertFalse(result["ok"])
        self.assertFalse(Path("/tmp/audio-separator-pwned.txt").exists())
        self.assertEqual(
            (app / "app.py").read_text(encoding="utf-8"), "print('installed')\n"
        )

    def test_rejects_symlink_escape(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        app = _standalone_tree(base)
        tar_path = base / "link.tar.gz"
        _write_tarball(
            tar_path,
            [
                ("file", "audio-separator-main/app.py", b"print('updated')\n"),
                (
                    "symlink",
                    "audio-separator-main/ui.css",
                    "../../outside-link",
                ),
            ],
        )
        with mock.patch(
            "urllib.request.urlopen", side_effect=self._serve_tarball(tar_path)
        ):
            result = app_updater.apply_update(str(app))
        self.assertFalse(result["ok"])
        self.assertFalse((app / "ui.css").is_symlink())
        self.assertEqual((app / "ui.css").read_text(encoding="utf-8"), "/* old */\n")
        self.assertEqual(
            (app / "app.py").read_text(encoding="utf-8"), "print('installed')\n"
        )

    def test_readonly_directory_returns_spanish_error(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        app = _standalone_tree(base)
        tar_path = base / "main.tar.gz"
        _write_tarball(
            tar_path,
            [("file", "audio-separator-main/app.py", b"print('updated')\n")],
        )
        mode = app.stat().st_mode
        app.chmod(stat.S_IREAD | stat.S_IEXEC)
        self.addCleanup(lambda: app.chmod(mode))
        with mock.patch(
            "urllib.request.urlopen", side_effect=self._serve_tarball(tar_path)
        ):
            result = app_updater.apply_update(str(app))
        self.assertFalse(result["ok"])
        lowered = result["message"].lower()
        self.assertTrue(
            "permiso" in lowered or "escritura" in lowered or "solo lectura" in lowered,
            result["message"],
        )
        app.chmod(mode)
        self.assertEqual(
            (app / "app.py").read_text(encoding="utf-8"), "print('installed')\n"
        )

    def test_cleans_temp_files_when_extract_fails(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        app = _standalone_tree(base)
        tar_path = base / "evil.tar.gz"
        _write_tarball(
            tar_path,
            [("file", "audio-separator-main/../../outside.txt", b"pwned")],
        )
        before = set(Path(tempfile.gettempdir()).glob("audio-separator-update-*"))
        with mock.patch(
            "urllib.request.urlopen", side_effect=self._serve_tarball(tar_path)
        ):
            result = app_updater.apply_update(str(app))
        self.assertFalse(result["ok"])
        after = set(Path(tempfile.gettempdir()).glob("audio-separator-update-*"))
        self.assertEqual(after, before)

    def test_download_network_error_is_spanish(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        app = _standalone_tree(Path(tmp.name))

        def _open(request, timeout=None):
            url = request.full_url if hasattr(request, "full_url") else str(request)
            if "api.github.com" in url:
                return _FakeResponse(
                    json.dumps(_github_commit_payload()).encode("utf-8")
                )
            raise URLError("timed out")

        with mock.patch("urllib.request.urlopen", side_effect=_open):
            result = app_updater.apply_update(str(app))
        self.assertFalse(result["ok"])
        self.assertIn("red", result["message"].lower())
        self.assertEqual(
            (app / "app.py").read_text(encoding="utf-8"), "print('installed')\n"
        )


class UpdaterUiCopyTests(unittest.TestCase):
    def test_settings_has_update_buttons(self):
        text = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("Actualizaciones", text)
        self.assertIn("Buscar actualizaciones", text)
        self.assertIn("Actualizar app", text)
        self.assertIn("check_updates_job", text)
        self.assertIn("apply_update_job", text)
        self.assertIn('elem_classes=["desk-split"]', text)

    def test_bundle_lists_updater_module(self):
        from bundle_py import BUNDLE_PY

        self.assertIn("app_updater.py", BUNDLE_PY)

    def test_standalone_build_writes_installed_commit(self):
        text = (ROOT / "scripts" / "build_standalone.sh").read_text(encoding="utf-8")
        self.assertIn(".installed_commit", text)


class UpdaterJobTests(unittest.TestCase):
    def test_check_job_shows_available_summary(self):
        import app_jobs

        fake = {
            "ok": True,
            "available": True,
            "current": LOCAL_SHA,
            "remote": REMOTE_SHA,
            "summary": COMMIT_MSG,
            "date": COMMIT_DATE,
            "message": "Hay una actualización disponible.",
            "needs_restart": False,
        }
        with mock.patch("app_updater.check_for_updates", return_value=fake):
            status, version, detail, check_btn, apply_btn = app_jobs.check_updates_job()
        self.assertIn("actualización", str(status.get("value", status)).lower())
        self.assertIn("Novedad:", detail)
        self.assertIn(COMMIT_MSG, detail)
        self.assertTrue(check_btn.get("interactive", True))
        self.assertTrue(apply_btn.get("interactive", True))
        self.assertIn("Versión instalada", version)

    def test_apply_job_asks_to_reopen(self):
        import app_jobs

        fake = {
            "ok": True,
            "available": False,
            "current": REMOTE_SHA,
            "remote": REMOTE_SHA,
            "summary": COMMIT_MSG,
            "date": COMMIT_DATE,
            "message": "App actualizada. Cerrá y volvé a abrir la app para aplicar los cambios.",
            "needs_restart": True,
        }
        with mock.patch("app_updater.apply_update", return_value=fake):
            with mock.patch("rvc_deps.ensure_for_install"):
                status, version, detail, apply_btn = app_jobs.apply_update_job()
        text = str(status.get("value", status)).lower()
        self.assertIn("cerr", text)
        self.assertIn("abr", text)
        self.assertIn("cerr", detail.lower())
        self.assertFalse(apply_btn.get("interactive", True))
        self.assertTrue(version)


if __name__ == "__main__":
    unittest.main()
