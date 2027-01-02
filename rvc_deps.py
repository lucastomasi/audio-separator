"""Scan third_party/vc/rvc imports and repair missing train/convert packages.

The trainer and converter subprocesses import every third-party module used
under the vendored Applio tree. Existing installs keep their venvs across
updates, so Completar instalación / Reparar pip-install the pinned wheels.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

# Owner Intel iMac hot-install, plus the rest of the Applio import set.
PINNED = {
    "setuptools": "setuptools==80.10.2",
    "noisereduce": "noisereduce==3.0.3",
    "torchfcpe": "torchfcpe==0.0.4",
    "stftpitchshift": "stftpitchshift==2.0",
    "beautifulsoup4": "beautifulsoup4==4.15.0",
    "bs4": "beautifulsoup4==4.15.0",
    "pkg_resources": "setuptools==80.10.2",
    "resampy": "resampy==0.4.3",
    "librosa": "librosa>=0.10,<0.11",
    "soxr": "soxr",
    "soundfile": "soundfile",
    "numpy": "numpy>=1.26,<2",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
    "torch": "torch==2.2.2",
    "torchaudio": "torchaudio==2.2.2",
    "torchcrepe": "torchcrepe==0.0.24",
    "faiss": "faiss-cpu==1.10.0",
    "einops": "einops",
    "local_attention": "local-attention==1.10.0",
    "pedalboard": "pedalboard",
    "tqdm": "tqdm",
    "tensorboard": "tensorboard",
    "transformers": "transformers==4.53.3",
    "huggingface_hub": "huggingface-hub==0.36.2",
    "requests": "requests",
    "wget": "wget",
    "av": "av>=15.1.0,<16",
}

# App (Gradio) venv: only the packages Entrenar needed on the owner's Mac
# when the train subprocess fell back to the main interpreter.
APP_PINS = (
    "setuptools==80.10.2",
    "noisereduce==3.0.3",
    "torchfcpe==0.0.4",
    "stftpitchshift==2.0",
    "beautifulsoup4==4.15.0",
)

# Product rule: never install Edge TTS. The vendored tts helper is unused.
SKIP_MODULES = frozenset(
    {
        "rvc",
        "edge_tts",
        "gradio",  # Applio GUI leftover; Convertir/Entrenar never import it
    }
)

MSG_OK = "Motor de voz listo: Entrenar y Convertir tienen todos los módulos."
MSG_MISSING = (
    "Faltan módulos para Entrenar o Convertir: {names}. "
    "Pulsá Reparar para instalarlos en esta Mac."
)
MSG_REPAIR_OK = "Listo. Ya están los módulos de Entrenar y Convertir."
MSG_REPAIR_FAIL = (
    "No pude instalar los módulos que faltan. "
    "Revisá la red y pulsá Reparar de nuevo."
)
MSG_REPAIR_NONE = "No faltaba ningún módulo. Entrenar y Convertir pueden seguir."


def app_root() -> Path:
    return Path(__file__).resolve().parent


def rvc_root() -> Path:
    return app_root() / "third_party" / "vc" / "rvc"


def _stdlib() -> frozenset[str]:
    names = getattr(sys, "stdlib_module_names", None)
    if names:
        return frozenset(names)
    return frozenset()


def _local_module_names(base: Path) -> set[str]:
    names: set[str] = set()
    vc = base.parent if base.name == "rvc" else base
    for folder in (base, vc, base / "train", vc / "rvc" / "train"):
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.suffix == ".py":
                names.add(path.stem)
            elif path.is_dir() and (path / "__init__.py").is_file():
                names.add(path.name)
    for path in base.rglob("*.py"):
        names.add(path.stem)
    return names


def scan_rvc_modules(root: Path | None = None) -> list[str]:
    """Top-level third-party modules imported anywhere under third_party/vc/rvc."""
    base = Path(root) if root is not None else rvc_root()
    found: set[str] = set()
    stdlib = _stdlib()
    local = _local_module_names(base) if base.is_dir() else set()
    if not base.is_dir():
        return []
    for path in base.rglob("*.py"):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.level:
                    continue
                names = [node.module.split(".")[0]]
            for name in names:
                if not name or name in stdlib or name in SKIP_MODULES or name in local:
                    continue
                found.add(name)
    # librosa still imports pkg_resources; setuptools>=81 dropped it.
    found.add("pkg_resources")
    return sorted(found)


def pip_requirement(module: str) -> str:
    return PINNED.get(module, module.replace("_", "-"))


def trainer_python() -> str:
    try:
        import rvc_train

        return rvc_train._engine_python()
    except Exception:
        return sys.executable


def app_python() -> str:
    return sys.executable


def _probe_script(modules: list[str]) -> str:
    listed = ", ".join(repr(name) for name in modules)
    return (
        "import importlib, json, sys\n"
        f"mods = [{listed}]\n"
        "missing = []\n"
        "for name in mods:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except Exception:\n"
        "        missing.append(name)\n"
        "sys.stdout.write(json.dumps(missing))\n"
    )


def missing_modules(python: str | None = None, modules: list[str] | None = None) -> list[str]:
    py = python or trainer_python()
    mods = list(modules) if modules is not None else scan_rvc_modules()
    if not mods:
        return []
    if not py or not os.path.isfile(py):
        return list(mods)
    try:
        proc = subprocess.run(
            [py, "-c", _probe_script(mods)],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(app_root() / "third_party" / "vc"),
            env={**os.environ, "PYTHONPATH": str(app_root() / "third_party" / "vc")},
        )
    except (OSError, subprocess.TimeoutExpired):
        return list(mods)
    if proc.returncode != 0:
        return list(mods)
    try:
        import json

        data = json.loads(proc.stdout or "[]")
    except ValueError:
        return list(mods)
    if not isinstance(data, list):
        return list(mods)
    return [str(item) for item in data]


def missing_app_modules(python: str | None = None) -> list[str]:
    needed = [
        "pkg_resources",
        "noisereduce",
        "torchfcpe",
        "stftpitchshift",
        "bs4",
    ]
    return missing_modules(python or app_python(), needed)


def check_report(python: str | None = None) -> dict:
    train_py = python or trainer_python()
    missing_train = missing_modules(train_py)
    missing_app = missing_app_modules()
    missing = []
    seen = set()
    for name in missing_train + missing_app:
        if name not in seen:
            seen.add(name)
            missing.append(name)
    ok = not missing
    if ok:
        message = MSG_OK
    else:
        message = MSG_MISSING.format(names=", ".join(missing))
    return {
        "ok": ok,
        "missing": missing,
        "missing_train": missing_train,
        "missing_app": missing_app,
        "trainer_python": train_py,
        "message": message,
        "needs_repair": not ok,
    }


def _pip_install(python: str, requirements: list[str]) -> None:
    if not requirements:
        return
    cmd = [
        python,
        "-m",
        "pip",
        "install",
        "--prefer-binary",
        *requirements,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-800:]
        raise RuntimeError(err or "pip install falló")


def repair(python: str | None = None) -> dict:
    """Install whatever the self-check found missing. Needs network."""
    report = check_report(python)
    if report["ok"]:
        return {**report, "repaired": False, "message": MSG_REPAIR_NONE}
    train_py = report["trainer_python"]
    app_py = app_python()
    try:
        train_reqs = []
        seen = set()
        for name in report["missing_train"]:
            req = pip_requirement(name)
            if req not in seen:
                seen.add(req)
                train_reqs.append(req)
        if train_reqs and train_py and os.path.isfile(train_py):
            _pip_install(train_py, train_reqs)
        app_reqs = []
        seen_app = set()
        for name in report["missing_app"]:
            req = PINNED.get(name) or pip_requirement(name)
            # Never pull transformers into the Gradio venv.
            if name in {"transformers", "huggingface_hub", "faiss", "torchcrepe"}:
                continue
            if req not in seen_app:
                seen_app.add(req)
                app_reqs.append(req)
        # Always refresh the owner-pinned set on the app venv.
        for pin in APP_PINS:
            if pin not in seen_app:
                seen_app.add(pin)
                app_reqs.append(pin)
        if app_reqs and app_py and os.path.isfile(app_py):
            if os.path.realpath(app_py) != os.path.realpath(train_py or ""):
                _pip_install(app_py, app_reqs)
            elif not train_reqs:
                _pip_install(app_py, app_reqs)
        # setuptools pin after other wheels so pkg_resources stays importable.
        for py in {train_py, app_py}:
            if py and os.path.isfile(py):
                _pip_install(py, ["setuptools==80.10.2"])
    except Exception:
        failed = check_report(python)
        return {
            **failed,
            "repaired": False,
            "message": MSG_REPAIR_FAIL,
        }
    after = check_report(python)
    if after["ok"]:
        return {**after, "repaired": True, "message": MSG_REPAIR_OK}
    return {**after, "repaired": False, "message": MSG_REPAIR_FAIL}


def ensure_for_install(log=None) -> dict:
    """Completar instalación / updater: install missing train packages."""
    report = check_report()
    if report["ok"]:
        if log:
            log("Módulos de Entrenar/Convertir: ok")
        return report
    if log:
        log("Faltan módulos: " + ", ".join(report["missing"]))
        log("Instalando paquetes de Entrenar/Convertir…")
    result = repair()
    if log:
        log(result.get("message") or "")
    if not result.get("ok"):
        raise RuntimeError(result.get("message") or MSG_REPAIR_FAIL)
    return result
