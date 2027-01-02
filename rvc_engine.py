"""Voice conversion: validate paths, scan .pth, run isolated engine."""
import os
import shutil

from picklescan.scanner import scan_file_path

from exports import copy_to_downloads, current_song_stem, export_label, export_stem
from library import rvc_support_dir
from vc_runner import ensure_vc_engine, run_vc_infer, vc_python, vc_root

RVC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rvc_models")


def _support_roots():
    roots = [rvc_support_dir(), RVC_DIR]
    return [root for root in roots if root]


def _is_transformers_hubert_dir(path):
    if not os.path.isdir(path):
        return False
    if not os.path.isfile(os.path.join(path, "config.json")):
        return False
    return any(
        os.path.isfile(os.path.join(path, name))
        for name in ("model.safetensors", "pytorch_model.bin")
    )


def local_hubert_path():
    for root in _support_roots():
        path = os.path.join(root, "hubert_base")
        if _is_transformers_hubert_dir(path):
            return path
    return None


def local_rmvpe_path():
    for root in _support_roots():
        path = os.path.join(root, "rmvpe.pt")
        if os.path.isfile(path):
            return path
    return None


def local_fcpe_path():
    for root in _support_roots():
        path = os.path.join(root, "fcpe.pt")
        if os.path.isfile(path):
            return path
    return None


def require_support_models():
    hubert = local_hubert_path()
    rmvpe = local_rmvpe_path()
    fcpe = local_fcpe_path()
    missing = []
    if not hubert:
        missing.append(
            "library/models/rvc/hubert_base/ (config.json + model.safetensors)"
        )
    if not rmvpe:
        missing.append("library/models/rvc/rmvpe.pt")
    if not fcpe:
        missing.append("library/models/rvc/fcpe.pt")
    if missing:
        raise ValueError(
            "Faltan los modelos locales de RVC. Pulsá Completar instalación: "
            + ", ".join(missing)
        )
    return hubert, rmvpe


def _replace_with_link(src, dest):
    """Point dest at src (symlink). Copy only if the OS refuses links."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    src = os.path.realpath(src)
    if os.path.isdir(dest) and not os.path.islink(dest):
        shutil.rmtree(dest)
    elif os.path.lexists(dest):
        os.unlink(dest)
    try:
        os.symlink(src, dest)
        return
    except OSError:
        pass
    if os.path.isdir(src):
        shutil.copytree(src, dest)
    else:
        shutil.copy2(src, dest)


def _package_writable(path):
    from app_env import path_is_writable

    return path_is_writable(path)


def apply_support_env(hubert=None, rmvpe=None, fcpe=None):
    """Publish HuBERT / RMVPE / FCPE locations for the isolated worker."""
    if hubert:
        os.environ["AUDIO_SEPARATOR_HUBERT_DIR"] = hubert
    if rmvpe:
        os.environ["AUDIO_SEPARATOR_RMVPE"] = rmvpe
    if fcpe:
        os.environ["AUDIO_SEPARATOR_FCPE"] = fcpe
    return hubert, rmvpe


def sync_support_into_applio():
    """Point Applio at library HuBERT / RMVPE. Never download.

    On a read-only .app (/Applications) do not mkdir or symlink inside
    third_party/vc. The worker reads AUDIO_SEPARATOR_HUBERT_DIR / RMVPE.
    """
    hubert, rmvpe = require_support_models()
    fcpe = local_fcpe_path()
    apply_support_env(hubert, rmvpe, fcpe)
    root = vc_root()
    if not _package_writable(root):
        return hubert, rmvpe
    pred = os.path.join(root, "rvc", "models", "predictors")
    emb = os.path.join(root, "rvc", "models", "embedders", "contentvec")
    try:
        os.makedirs(pred, exist_ok=True)
        os.makedirs(emb, exist_ok=True)
    except OSError:
        return hubert, rmvpe
    for name in (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
        "pytorch_model.bin",
    ):
        src = os.path.join(hubert, name)
        if os.path.isfile(src):
            try:
                _replace_with_link(src, os.path.join(emb, name))
            except OSError:
                return hubert, rmvpe
    dest_ok = os.path.isfile(os.path.join(emb, "model.safetensors")) or os.path.isfile(
        os.path.join(emb, "pytorch_model.bin")
    )
    src_ok = os.path.isfile(os.path.join(hubert, "model.safetensors")) or os.path.isfile(
        os.path.join(hubert, "pytorch_model.bin")
    )
    if not dest_ok and not src_ok:
        raise ValueError("Faltan pesos locales. Pulsá Completar instalación.")
    try:
        _replace_with_link(rmvpe, os.path.join(pred, "rmvpe.pt"))
    except OSError:
        pass
    if fcpe:
        try:
            _replace_with_link(fcpe, os.path.join(pred, "fcpe.pt"))
        except OSError:
            pass
    return hubert, rmvpe


def _scan_model(model_path):
    try:
        result = scan_file_path(model_path)
    except Exception as exc:
        raise ValueError(f"No se pudo revisar el modelo: {exc}") from exc
    infected = getattr(result, "infected_files", 0) or 0
    issues_count = getattr(result, "issues_count", 0) or 0
    suspicious = getattr(result, "suspicious_count", 0) or 0
    if infected or issues_count or suspicious:
        raise ValueError("El archivo del modelo no pasó la revisión de seguridad.")


def convert_voice(
    audio_path,
    model_path,
    index_path=None,
    *,
    pitch=0,
    index_rate=0.66,
    f0_method="rmvpe",
    protect=0.33,
    filter_radius=0,
    rms_mix_rate=0.25,
    copy_downloads=True,
    guide_f0_audio=None,
    melody_strength=0.0,
    post_process=True,
    formant_shift=0.0,
    keep_unvoiced=True,
    auto_pitch=False,
    preview_only=False,
):
    """Convert with a library .pth (+ optional .index) via isolated engine."""
    if isinstance(audio_path, dict):
        audio_path = audio_path.get("path") or audio_path.get("name")
    if isinstance(model_path, dict):
        model_path = model_path.get("path") or model_path.get("name")
    if not audio_path or not os.path.isfile(str(audio_path)):
        raise ValueError(
            "Falta la pista de voz a convertir (archivo inexistente)."
        )
    if not model_path or not os.path.isfile(str(model_path)):
        raise ValueError("Falta el modelo RVC (.pth) en disco.")
    import occupancy

    nested = False
    snap = occupancy.snapshot()
    if (
        snap is not None
        and snap.holder == occupancy.HOLD_LYRIC
        and snap.pid == os.getpid()
    ):
        nested = True
    else:
        occupancy.clear_cancel()
        occupancy.acquire(occupancy.HOLD_CONVERT)
    work_audio = str(audio_path)
    preview_tmp = None
    try:
        occupancy.raise_if_cancelled()
        require_support_models()
        sync_support_into_applio()
        _scan_model(str(model_path))
        if preview_only:
            from vc_quality import extract_preview_clip
            import tempfile

            handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            handle.close()
            preview_tmp = handle.name
            work_audio = extract_preview_clip(str(audio_path), preview_tmp)
        pitch_value = int(pitch or 0)
        proposed = False
        threshold = 155.0
        if auto_pitch:
            try:
                from library import inspect_voice_model
                from vc_pitch import median_voiced_f0, model_target_hz, suggest_pitch_shift
                import audio_io

                wave, sr = audio_io.load(work_audio, mono=True, sr=16000)
                source_hz = median_voiced_f0(wave, sr)
                target_hz = model_target_hz(inspect_voice_model(str(model_path)))
                suggested = suggest_pitch_shift(source_hz, target_hz)
                if pitch_value == 0:
                    pitch_value = suggested
                proposed = True
                threshold = float(target_hz or 155.0)
            except Exception:
                proposed = False
        produced = run_vc_infer(
            work_audio,
            str(model_path),
            index_path,
            pitch=pitch_value,
            index_rate=index_rate,
            f0_method=f0_method,
            protect=protect,
            filter_radius=filter_radius,
            rms_mix_rate=rms_mix_rate,
            guide_f0_audio=guide_f0_audio,
            melody_strength=melody_strength,
            proposed_pitch=proposed,
            proposed_pitch_threshold=threshold,
        )
        occupancy.raise_if_cancelled()
        if post_process or abs(float(formant_shift or 0.0)) >= 0.05 or keep_unvoiced:
            try:
                from vc_quality import post_process_vocal

                polished = produced + ".polish.wav"
                produced = post_process_vocal(
                    produced,
                    work_audio,
                    polished,
                    enable=bool(post_process),
                    formant_semitones=float(formant_shift or 0.0),
                    keep_unvoiced=bool(keep_unvoiced),
                )
            except Exception:
                pass
    finally:
        if preview_tmp:
            try:
                os.remove(preview_tmp)
            except OSError:
                pass
        if not nested:
            occupancy.release(occupancy.HOLD_CONVERT)
    if not copy_downloads:
        return produced
    song = current_song_stem(audio_path)
    label = export_label(song, "voz", export_stem(model_path))
    _, copied = copy_to_downloads([produced], [label], song=song)
    return copied[0] if copied else produced
