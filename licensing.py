"""Offline Premium licensing for Audio Separator.

License keys are Ed25519-signed. The app ships only the public key.
Validation never needs the network. Subscription keys carry ``exp``
(billing period end plus a few days of grace) and a subscription id.
When the Mac is online the app silently refreshes the key; offline it
keeps working until ``exp``. An optional activation URL may be set, but
a failed online check never blocks a locally valid key.

User data lives in Application Support so updates keep the license.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone

# Public half of the issuing key. Replace after `scripts/issue_license.py keygen`.
# The private key must never be committed.
PUBLIC_KEY_B64 = "vigy/aEA3p62n3cMaAeUEfdwzEJ9hlbhOkv/+7yWg6k="

KEY_PREFIX = "AS1"
PLAN_PREMIUM = "premium"
PLAN_FREE = "free"
PLAN_TRIAL = "trial"

TRIAL_DAYS = 7
FREE_MAX_SECONDS = 4 * 60
FREE_DAILY_SEPARATIONS = 5
FREE_EXPORT_FORMATS = frozenset({"MP3"})
PREMIUM_EXPORT_FORMATS = frozenset({"MP3", "WAV", "FLAC"})

LICENSE_FILENAME = "license.json"
TRIAL_FILENAME = "trial.json"
USAGE_FILENAME = "usage.json"
ONBOARDING_FILENAME = "onboarding.json"

CHECKOUT_URL_ENV = "AUDIO_SEPARATOR_CHECKOUT_URL"
# Production landing / checkout. Override with AUDIO_SEPARATOR_CHECKOUT_URL.
DEFAULT_CHECKOUT_URL = "https://audio-separator.lucas-tomasi.workers.dev/#suscribirme"
LICENSE_SERVER_ENV = "AUDIO_SEPARATOR_LICENSE_SERVER"
DEFAULT_LICENSE_SERVER = "https://audio-separator.lucas-tomasi.workers.dev"
MANAGE_URL_ENV = "AUDIO_SEPARATOR_MANAGE_URL"
DEFAULT_MANAGE_URL = "https://www.mercadopago.com.ar/subscriptions"
ACTIVATION_URL_ENV = "AUDIO_SEPARATOR_ACTIVATION_URL"
PUBKEY_ENV = "AUDIO_SEPARATOR_LICENSE_PUBKEY"

GRACE_DAYS = 5
REFRESH_INTERVAL_SECONDS = 86400
REFRESH_FILENAME = "license_refresh.json"

STATE_ACTIVE = "activa"
STATE_PENDING = "renovacion_pendiente"
STATE_EXPIRED = "vencida"

_TRIAL_PEPPER = b"audio-separator-trial-v1"
_LICENSE_PEPPER = b"audio-separator-license-v1"

FEATURE_YOUTUBE = "youtube"
FEATURE_RVC = "rvc"
FEATURE_TRAIN = "train"
FEATURE_LYRIC = "lyric"
FEATURE_BATCH = "batch"
FEATURE_BEST_MODELS = "best_models"
FEATURE_LOSSLESS = "lossless"
FEATURE_LONG_SONG = "long_song"
FEATURE_DAILY = "daily"
FEATURE_SONG = "song"
FEATURE_AUTOGRAPP = "autograpp"

UPSELL = {
    FEATURE_YOUTUBE: (
        "YouTube es Premium. En Gratis cargá un archivo de tu Mac. "
        "Activá la licencia en Ajustes → Licencia, o comprá Premium."
    ),
    FEATURE_RVC: (
        "Convertir voz (clonación RVC) es Premium. "
        "La prueba de 7 días o una licencia lo desbloquean. "
        "Andá a Ajustes → Licencia."
    ),
    FEATURE_TRAIN: (
        "Entrenar una voz RVC es Premium. "
        "Activá la licencia en Ajustes → Licencia, o comprá Premium."
    ),
    FEATURE_LYRIC: (
        "Cambiar letra es Premium. "
        "Activá la licencia en Ajustes → Licencia, o comprá Premium."
    ),
    FEATURE_BATCH: (
        "Separar varias canciones de una vez es Premium. "
        "En Gratis procesá de a una. Ajustes → Licencia."
    ),
    FEATURE_BEST_MODELS: (
        "«Solo voz principal» y «Quitar reverb» usan los mejores modelos y son Premium. "
        "En Gratis queda la separación de voz e instrumental."
    ),
    FEATURE_LOSSLESS: (
        "WAV y FLAC son Premium. En Gratis la exportación es MP3. "
        "Ajustes → Licencia."
    ),
    FEATURE_LONG_SONG: (
        "En Gratis la canción puede durar hasta 4 minutos. "
        "Premium no tiene ese tope. Ajustes → Licencia."
    ),
    FEATURE_DAILY: (
        "Llegaste a las 5 separaciones de hoy en Gratis. "
        "Mañana se renueva, o pasate a Premium para no tener tope."
    ),
    FEATURE_SONG: (
        "Generar canción es Premium. "
        "Activá la licencia en Ajustes → Licencia, o comprá Premium."
    ),
    FEATURE_AUTOGRAPP: (
        "Registrar autoría en Autograpp es Premium. "
        "La huella se calcula en esta Mac. Ajustes → Licencia."
    ),
}


class LicenseError(ValueError):
    """User-facing license or plan failure. Message is Spanish."""


@dataclass(frozen=True)
class Entitlement:
    plan: str
    premium: bool
    email: str | None
    expires_at: int | None
    trial_days_left: int
    source: str
    label: str
    subscription_state: str = ""
    subscription_id: str | None = None
    period_end: int | None = None

    def badge(self) -> str:
        if self.plan == PLAN_PREMIUM:
            if self.subscription_state == STATE_PENDING:
                return "Premium · renovación"
            return "Premium"
        if self.plan == PLAN_TRIAL:
            left = max(0, int(self.trial_days_left))
            return f"Prueba · {left} d"
        if self.subscription_state == STATE_EXPIRED:
            return "Gratis · vencida"
        return "Gratis"


def _now() -> float:
    override = os.environ.get("AUDIO_SEPARATOR_LICENSE_NOW")
    if override:
        return float(override)
    return time.time()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def public_key_bytes() -> bytes:
    override = (os.environ.get(PUBKEY_ENV) or "").strip()
    raw = override or PUBLIC_KEY_B64
    try:
        key = base64.b64decode(raw)
    except Exception as exc:
        raise LicenseError("La clave pública de licencias no es válida.") from exc
    if len(key) != 32:
        raise LicenseError("La clave pública de licencias no es válida.")
    return key


def canonical_payload(payload: dict) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def encode_key(payload: dict, signature: bytes) -> str:
    return f"{KEY_PREFIX}.{_b64url_encode(canonical_payload(payload))}.{_b64url_encode(signature)}"


def parse_key(license_key: str) -> tuple[dict, bytes, bytes]:
    text = (license_key or "").strip().replace(" ", "").replace("\n", "")
    parts = text.split(".")
    if len(parts) != 3 or parts[0] != KEY_PREFIX:
        raise LicenseError("Esa clave no tiene el formato de Audio Separator.")
    try:
        payload_raw = _b64url_decode(parts[1])
        signature = _b64url_decode(parts[2])
        payload = json.loads(payload_raw.decode("utf-8"))
    except Exception as exc:
        raise LicenseError("Esa clave está incompleta o dañada.") from exc
    if not isinstance(payload, dict):
        raise LicenseError("Esa clave está incompleta o dañada.")
    if canonical_payload(payload) != payload_raw:
        raise LicenseError("Esa clave fue alterada.")
    return payload, payload_raw, signature


def verify_signature(payload_raw: bytes, signature: bytes) -> None:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(public_key_bytes()).verify(
            signature, payload_raw
        )
    except InvalidSignature as exc:
        raise LicenseError("Esa clave no es auténtica.") from exc
    except LicenseError:
        raise
    except Exception as exc:
        raise LicenseError("No pude verificar la clave.") from exc


def _optional_int(value, error_message: str) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise LicenseError(error_message) from exc


def inspect_key(
    license_key: str, *, now: float | None = None, allow_expired: bool = False
) -> dict:
    payload, payload_raw, signature = parse_key(license_key)
    verify_signature(payload_raw, signature)
    plan = str(payload.get("plan") or "").strip().lower()
    email = str(payload.get("email") or "").strip()
    if plan != PLAN_PREMIUM:
        raise LicenseError("Esa clave no es de Premium.")
    if not email or "@" not in email:
        raise LicenseError("Esa clave no tiene un email válido.")
    expires_at = _optional_int(
        payload.get("exp"), "Esa clave tiene un vencimiento inválido."
    )
    period_end = _optional_int(
        payload.get("pend"), "Esa clave tiene un vencimiento inválido."
    )
    stamp = _now() if now is None else now
    expired = bool(expires_at is not None and stamp >= expires_at)
    if expired and not allow_expired:
        raise LicenseError("Esa licencia ya venció.")
    sid = str(payload.get("sid") or "").strip() or None
    return {
        "email": email,
        "plan": plan,
        "exp": expires_at,
        "pend": period_end,
        "sid": sid,
        "iat": payload.get("iat"),
        "expired": expired,
        "payload": payload,
    }


def subscription_state_for(info: dict, *, now: float | None = None) -> str:
    """activa / renovacion_pendiente / vencida for a verified payload."""
    stamp = _now() if now is None else now
    exp = info.get("exp")
    if exp is None:
        return STATE_ACTIVE
    if stamp >= int(exp):
        return STATE_EXPIRED
    pend = info.get("pend")
    if pend is None:
        pend = int(exp) - GRACE_DAYS * 86400
    if stamp >= int(pend):
        return STATE_PENDING
    return STATE_ACTIVE


def _data_file(name: str) -> str:
    from app_env import data_dir

    return os.path.join(data_dir(), name)


def license_path() -> str:
    return _data_file(LICENSE_FILENAME)


def trial_path() -> str:
    return _data_file(TRIAL_FILENAME)


def usage_path() -> str:
    return _data_file(USAGE_FILENAME)


def onboarding_path() -> str:
    return _data_file(ONBOARDING_FILENAME)


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: str, data: dict) -> None:
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _mac(pepper: bytes, *parts: object) -> str:
    msg = ":".join(str(part) for part in parts).encode("utf-8")
    return hmac.new(pepper, msg, hashlib.sha256).hexdigest()


def _trial_mac(started_at: int, last_seen: int) -> str:
    return _mac(_TRIAL_PEPPER, started_at, last_seen)


def _license_mac(key: str, activated_at: int) -> str:
    return _mac(_LICENSE_PEPPER, key, activated_at)


def ensure_trial() -> dict:
    path = trial_path()
    data = _read_json(path)
    now = int(_now())
    if data:
        try:
            started = int(data["started_at"])
            last_seen = int(data.get("last_seen") or started)
            mac = str(data.get("mac") or "")
        except (KeyError, TypeError, ValueError):
            data = None
        else:
            if not hmac.compare_digest(mac, _trial_mac(started, last_seen)):
                # Tampered trial: do not grant extra days.
                return {
                    "started_at": started,
                    "last_seen": last_seen,
                    "mac": mac,
                    "tampered": True,
                }
            if now + 300 < last_seen:
                # Clock went backwards: keep last_seen, do not extend.
                return {
                    "started_at": started,
                    "last_seen": last_seen,
                    "mac": mac,
                    "tampered": False,
                }
            if now > last_seen:
                last_seen = now
                record = {
                    "started_at": started,
                    "last_seen": last_seen,
                    "mac": _trial_mac(started, last_seen),
                }
                _write_json(path, record)
                return {**record, "tampered": False}
            return {
                "started_at": started,
                "last_seen": last_seen,
                "mac": mac,
                "tampered": False,
            }
    record = {
        "started_at": now,
        "last_seen": now,
        "mac": _trial_mac(now, now),
    }
    _write_json(path, record)
    return {**record, "tampered": False}


def _trial_days_left(trial: dict) -> int:
    if trial.get("tampered"):
        return 0
    started = int(trial["started_at"])
    last_seen = int(trial["last_seen"])
    elapsed = max(0, last_seen - started)
    remaining = TRIAL_DAYS * 86400 - elapsed
    if remaining <= 0:
        return 0
    return max(1, int((remaining + 86399) // 86400))


def _stored_license() -> dict | None:
    data = _read_json(license_path())
    if not data:
        return None
    key = str(data.get("key") or "").strip()
    try:
        activated_at = int(data.get("activated_at") or 0)
    except (TypeError, ValueError):
        return None
    mac = str(data.get("mac") or "")
    if not key or not hmac.compare_digest(mac, _license_mac(key, activated_at)):
        return None
    return {"key": key, "activated_at": activated_at}


def current_entitlement() -> Entitlement:
    try:
        from app_env import web_mode
        from web_context import current_user

        if web_mode():
            user = current_user()
            if user is not None:
                return Entitlement(
                    plan=PLAN_PREMIUM,
                    premium=True,
                    email=user.email,
                    expires_at=user.exp,
                    trial_days_left=0,
                    source="license",
                    label=user.label or "Premium · online",
                    subscription_state=STATE_ACTIVE,
                )
            return Entitlement(
                plan=PLAN_FREE,
                premium=False,
                email=None,
                expires_at=None,
                trial_days_left=0,
                source="free",
                label="Entrá con tu clave Premium",
            )
    except Exception:
        pass
    stored = _stored_license()
    expired_email = None
    expired_sid = None
    expired_exp = None
    if stored:
        try:
            info = inspect_key(stored["key"], allow_expired=True)
            state = subscription_state_for(info)
            if state != STATE_EXPIRED:
                exp = info["exp"]
                label = "Premium · activa"
                if state == STATE_PENDING:
                    label = "Premium · renovación pendiente"
                elif exp:
                    when = datetime.fromtimestamp(exp, tz=timezone.utc).strftime(
                        "%Y-%m-%d"
                    )
                    label = f"Premium · activa · vence {when}"
                return Entitlement(
                    plan=PLAN_PREMIUM,
                    premium=True,
                    email=info["email"],
                    expires_at=exp,
                    trial_days_left=0,
                    source="license",
                    label=label,
                    subscription_state=state,
                    subscription_id=info.get("sid"),
                    period_end=info.get("pend"),
                )
            expired_email = info["email"]
            expired_sid = info.get("sid")
            expired_exp = info.get("exp")
        except LicenseError:
            pass
    trial = ensure_trial()
    left = _trial_days_left(trial)
    if left > 0:
        return Entitlement(
            plan=PLAN_TRIAL,
            premium=True,
            email=None,
            expires_at=int(trial["started_at"]) + TRIAL_DAYS * 86400,
            trial_days_left=left,
            source="trial",
            label=f"Prueba Premium · {left} día{'s' if left != 1 else ''}",
        )
    label = "Gratis"
    state = ""
    if expired_email:
        label = "Gratis · suscripción vencida"
        state = STATE_EXPIRED
    return Entitlement(
        plan=PLAN_FREE,
        premium=False,
        email=expired_email,
        expires_at=expired_exp,
        trial_days_left=0,
        source="free",
        label=label,
        subscription_state=state,
        subscription_id=expired_sid,
    )


def is_premium() -> bool:
    return current_entitlement().premium


def upsell_message(feature: str) -> str:
    return UPSELL.get(
        feature,
        "Esa función es Premium. Activá la licencia en Ajustes → Licencia.",
    )


def require_premium(feature: str) -> None:
    if not is_premium():
        raise LicenseError(upsell_message(feature))


def checkout_url() -> str:
    value = (os.environ.get(CHECKOUT_URL_ENV) or "").strip()
    return value or DEFAULT_CHECKOUT_URL


def license_server_url() -> str:
    value = (os.environ.get(LICENSE_SERVER_ENV) or "").strip().rstrip("/")
    if value:
        return value
    checkout = checkout_url()
    if "://" in checkout:
        from urllib.parse import urlsplit

        parts = urlsplit(checkout)
        if parts.scheme and parts.netloc:
            return f"{parts.scheme}://{parts.netloc}"
    return DEFAULT_LICENSE_SERVER


def manage_url() -> str:
    value = (os.environ.get(MANAGE_URL_ENV) or "").strip()
    return value or DEFAULT_MANAGE_URL


def open_checkout() -> str:
    url = checkout_url()
    try:
        webbrowser.open(url)
    except Exception:
        pass
    return url


def open_manage() -> str:
    url = manage_url()
    stored = _stored_license()
    if stored:
        try:
            info = inspect_key(stored["key"], allow_expired=True)
            sid = info.get("sid")
            if sid:
                url = f"{license_server_url()}/gestionar?sid={sid}"
        except LicenseError:
            pass
    try:
        webbrowser.open(url)
    except Exception:
        pass
    return url


def _optional_online_check(license_key: str) -> None:
    url = (os.environ.get(ACTIVATION_URL_ENV) or "").strip()
    if not url:
        return
    try:
        import urllib.request

        payload = json.dumps({"key": license_key}).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=4) as response:
            if response.status >= 400:
                return
    except Exception:
        # Offline use must keep working.
        return


def activate(license_key: str) -> Entitlement:
    info = inspect_key(license_key)
    _optional_online_check(license_key.strip())
    activated_at = int(_now())
    key = license_key.strip().replace(" ", "").replace("\n", "")
    record = {
        "key": key,
        "activated_at": activated_at,
        "email": info["email"],
        "mac": _license_mac(key, activated_at),
    }
    if info.get("sid"):
        record["sid"] = info["sid"]
    _write_json(license_path(), record)
    _write_json(
        refresh_path(),
        {"last_refresh_at": activated_at, "last_attempt_at": activated_at},
    )
    return current_entitlement()


def deactivate() -> Entitlement:
    path = license_path()
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    return current_entitlement()


def media_duration_seconds(path) -> float | None:
    if isinstance(path, dict):
        path = path.get("path") or path.get("name")
    if isinstance(path, (list, tuple)) and path:
        return media_duration_seconds(path[0])
    if not path or not os.path.isfile(str(path)):
        return None
    try:
        import soundfile as sf

        return float(sf.info(str(path)).duration)
    except Exception:
        pass
    try:
        import audio_io as librosa

        return float(librosa.get_duration(filename=str(path)))
    except Exception:
        return None


def _today() -> str:
    return datetime.fromtimestamp(_now(), tz=timezone.utc).strftime("%Y-%m-%d")


def usage_today() -> int:
    data = _read_json(usage_path()) or {}
    if data.get("day") != _today():
        return 0
    try:
        return max(0, int(data.get("separations") or 0))
    except (TypeError, ValueError):
        return 0


def record_separation(count: int = 1) -> int:
    day = _today()
    used = usage_today() + max(1, int(count))
    _write_json(usage_path(), {"day": day, "separations": used})
    return used


def remaining_separations_today() -> int | None:
    if is_premium():
        return None
    return max(0, FREE_DAILY_SEPARATIONS - usage_today())


def guard_separation(
    media_file,
    *,
    main=False,
    dereverb=False,
    target_format="WAV",
    batch_count=1,
) -> None:
    if is_premium():
        return
    if batch_count > 1:
        raise LicenseError(upsell_message(FEATURE_BATCH))
    fmt = str(target_format or "MP3").strip().upper()
    if fmt not in FREE_EXPORT_FORMATS:
        raise LicenseError(upsell_message(FEATURE_LOSSLESS))
    if main or dereverb:
        raise LicenseError(upsell_message(FEATURE_BEST_MODELS))
    duration = media_duration_seconds(media_file)
    if duration is not None and duration > FREE_MAX_SECONDS + 0.5:
        raise LicenseError(upsell_message(FEATURE_LONG_SONG))
    if usage_today() + max(1, int(batch_count)) > FREE_DAILY_SEPARATIONS:
        raise LicenseError(upsell_message(FEATURE_DAILY))


def needs_onboarding() -> bool:
    data = _read_json(onboarding_path())
    return not (data and data.get("dismissed"))


def dismiss_onboarding() -> None:
    _write_json(onboarding_path(), {"dismissed": True, "at": int(_now())})


def refresh_path() -> str:
    return _data_file(REFRESH_FILENAME)


def _post_json(url: str, payload: dict, timeout: float = 6) -> dict | None:
    import urllib.error
    import urllib.request

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "AudioSeparator-License",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def maybe_refresh(*, force: bool = False) -> Entitlement:
    """Ask the license server for a renewed key. Offline use keeps working."""
    stored = _stored_license()
    now = int(_now())
    meta = _read_json(refresh_path()) or {}
    last = 0
    try:
        last = int(meta.get("last_refresh_at") or 0)
    except (TypeError, ValueError):
        last = 0
    if stored and not force and last and now - last < REFRESH_INTERVAL_SECONDS:
        return current_entitlement()
    _write_json(
        refresh_path(),
        {**meta, "last_attempt_at": now, "last_refresh_at": last},
    )
    if not stored:
        return current_entitlement()
    data = _post_json(
        f"{license_server_url()}/license/refresh",
        {"key": stored["key"]},
    )
    if not data:
        return current_entitlement()
    new_key = str(data.get("key") or "").strip()
    if new_key:
        try:
            activate(new_key)
        except LicenseError:
            pass
    _write_json(
        refresh_path(),
        {"last_refresh_at": now, "last_attempt_at": now},
    )
    return current_entitlement()


def restore_purchase(email: str) -> str:
    address = (email or "").strip()
    if "@" not in address:
        raise LicenseError("Escribí el email con el que pagaste Premium.")
    data = _post_json(
        f"{license_server_url()}/license/restore",
        {"email": address},
        timeout=8,
    )
    if not data:
        raise LicenseError(
            "No pude contactar el servidor de licencias. "
            "Revisá internet e intentá de nuevo."
        )
    if data.get("ok"):
        return (
            "Si hay una suscripción activa con ese email, "
            "te reenviamos la clave. Revisá tu correo (y spam)."
        )
    message = str(data.get("error") or "").strip()
    raise LicenseError(message or "No pude restaurar la compra.")


def status_markdown() -> str:
    ent = current_entitlement()
    lines = [f"**Estado:** {ent.label}"]
    if ent.email:
        lines.append(f"**Email:** {ent.email}")
    if ent.subscription_state == STATE_ACTIVE and ent.plan == PLAN_PREMIUM:
        lines.append("Suscripción **activa**. Premium funciona sin internet hasta el vencimiento.")
    if ent.subscription_state == STATE_PENDING:
        lines.append(
            "Renovación **pendiente**. Seguís en Premium unos días de gracia "
            "mientras Mercado Pago cobra el mes. Si no se acredita, volvés a Gratis "
            "y tus archivos no se tocan."
        )
    if ent.subscription_state == STATE_EXPIRED:
        lines.append(
            "La suscripción **venció**. Volviste a Gratis. "
            "Tus canciones, voces y exportaciones siguen en esta Mac. "
            "Renová o restaurá la compra con el email de Mercado Pago."
        )
    if ent.plan == PLAN_TRIAL:
        lines.append(
            f"Te quedan **{ent.trial_days_left}** día"
            f"{'s' if ent.trial_days_left != 1 else ''} de prueba Premium."
        )
    if ent.plan == PLAN_FREE and ent.subscription_state != STATE_EXPIRED:
        left = remaining_separations_today()
        lines.append(
            f"Hoy te quedan **{left}** de {FREE_DAILY_SEPARATIONS} separaciones. "
            f"Tope: {FREE_MAX_SECONDS // 60} minutos, exportación MP3."
        )
    elif ent.plan == PLAN_FREE:
        left = remaining_separations_today()
        lines.append(
            f"Hoy te quedan **{left}** de {FREE_DAILY_SEPARATIONS} separaciones. "
            f"Tope: {FREE_MAX_SECONDS // 60} minutos, exportación MP3."
        )
    lines.append(
        "La licencia se guarda en esta Mac y se valida sin internet. "
        "Si hay red, la app renueva la clave sola. "
        "Las actualizaciones no la borran."
    )
    return "\n\n".join(lines)


def limits_markdown() -> str:
    return (
        "**Gratis:** separar voz e instrumental, recortar, unir, acordes, "
        f"exportar MP3, hasta {FREE_MAX_SECONDS // 60} minutos por canción, "
        f"{FREE_DAILY_SEPARATIONS} separaciones por día.\n\n"
        "**Premium:** Convertir (RVC), Entrenar, Cambiar letra, Generar canción, "
        "YouTube, mejores modelos (voz principal y quitar reverb), WAV/FLAC, "
        "varias canciones a la vez, registrar autoría en Autograpp, "
        "sin tope de duración ni de cantidad.\n\n"
        f"**Prueba:** {TRIAL_DAYS} días de Premium en el primer arranque."
    )


def _about_processing_line() -> str:
    try:
        from app_env import web_mode

        if web_mode():
            from web_mode import PRIVACY_NOTE

            return PRIVACY_NOTE
    except Exception:
        pass
    return "Todo el audio se procesa en esta Mac. No es un servicio online."


def about_markdown() -> str:
    from version import APP_COPYRIGHT, APP_NAME, APP_VERSION

    notice = ""
    try:
        from app_env import package_dir

        path = os.path.join(package_dir(), "NOTICE.md")
        if os.path.isfile(path):
            notice = open(path, encoding="utf-8").read().strip()
    except OSError:
        notice = ""
    ent = current_entitlement()
    bits = [
        f"# {APP_NAME}",
        f"**Versión {APP_VERSION}**",
        f"**Licencia:** {ent.label}",
        APP_COPYRIGHT,
        _about_processing_line(),
        limits_markdown(),
    ]
    if notice:
        bits.append("## Modelos y créditos\n\n" + notice)
    return "\n\n".join(bits)


def badge_markdown() -> str:
    ent = current_entitlement()
    return f"**{ent.badge()}**"


def welcome_markdown() -> str:
    ent = current_entitlement()
    trial = ""
    if ent.plan == PLAN_TRIAL:
        trial = (
            f" Tenés **{ent.trial_days_left} días** de prueba Premium "
            "para Convertir, Cambiar letra, YouTube y WAV."
        )
    return (
        "### Bienvenido a Audio Separator\n\n"
        "Un estudio local para separar, convertir y unir. "
        "El audio no sale de esta Mac."
        f"{trial}\n\n"
        "1. Cargá una canción\n"
        "2. Separá\n"
        "3. Si tenés Premium: convertí la voz o cambiá la letra\n"
        "4. Uní y abrí la carpeta en Descargas"
    )


def upsell_markdown(feature: str) -> str:
    if is_premium():
        return ""
    return f"**Premium.** {upsell_message(feature)}"
