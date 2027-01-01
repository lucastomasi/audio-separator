#!/usr/bin/env python3
"""Generate an Ed25519 issuing keypair and sign Audio Separator licenses.

The private key must stay off the repo and off user Macs.
The app ships only the public key (licensing.PUBLIC_KEY_B64).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from licensing import (  # noqa: E402
    PLAN_PREMIUM,
    canonical_payload,
    encode_key,
    inspect_key,
)


def _raw_private(path: Path) -> bytes:
    text = path.read_text(encoding="utf-8").strip()
    if "BEGIN" in text:
        from cryptography.hazmat.primitives import serialization

        key = serialization.load_pem_private_key(text.encode("utf-8"), password=None)
        return key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
    raw = base64.b64decode(text)
    if len(raw) != 32:
        raise SystemExit("La clave privada tiene que ser 32 bytes o PEM Ed25519.")
    return raw


def cmd_keygen(args: argparse.Namespace) -> int:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization

    out = Path(args.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    private = Ed25519PrivateKey.generate()
    priv_raw = private.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    pub_raw = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    priv_path = out / "license_private.pem"
    pub_path = out / "license_public.b64"
    priv_path.write_bytes(pem)
    os.chmod(priv_path, 0o600)
    pub_b64 = base64.b64encode(pub_raw).decode("ascii")
    pub_path.write_text(pub_b64 + "\n", encoding="utf-8")
    (out / "license_private.b64").write_text(
        base64.b64encode(priv_raw).decode("ascii") + "\n", encoding="utf-8"
    )
    print(f"Clave privada: {priv_path}")
    print(f"Clave pública: {pub_b64}")
    print("Pegá esa clave pública en licensing.PUBLIC_KEY_B64 antes de vender.")
    if args.write_public:
        licensing_py = ROOT / "licensing.py"
        text = licensing_py.read_text(encoding="utf-8")
        import re

        updated, n = re.subn(
            r'PUBLIC_KEY_B64 = "[^"]+"',
            f'PUBLIC_KEY_B64 = "{pub_b64}"',
            text,
            count=1,
        )
        if n != 1:
            raise SystemExit("No encontré PUBLIC_KEY_B64 en licensing.py")
        licensing_py.write_text(updated, encoding="utf-8")
        print(f"Actualicé {licensing_py}")
    return 0


def cmd_issue(args: argparse.Namespace) -> int:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    email = (args.email or "").strip()
    if "@" not in email:
        raise SystemExit("Pasá un email válido con --email.")
    plan = (args.plan or PLAN_PREMIUM).strip().lower()
    if plan != PLAN_PREMIUM:
        raise SystemExit("El único plan firmado es premium.")
    now = int(time.time())
    payload = {
        "v": 1,
        "email": email,
        "plan": plan,
        "iat": now,
        "exp": None,
    }
    if args.days:
        payload["exp"] = now + int(args.days) * 86400
    elif args.exp:
        payload["exp"] = int(args.exp)
    if args.sid:
        payload["sid"] = str(args.sid).strip()
    if args.pend:
        payload["pend"] = int(args.pend)
    elif payload.get("exp"):
        payload["pend"] = int(payload["exp"]) - 5 * 86400
    private = Ed25519PrivateKey.from_private_bytes(_raw_private(Path(args.private_key)))
    signature = private.sign(canonical_payload(payload))
    key = encode_key(payload, signature)
    print(key)
    if args.out:
        Path(args.out).write_text(key + "\n", encoding="utf-8")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    info = inspect_key(args.key)
    print(json.dumps({k: info[k] for k in ("email", "plan", "exp", "iat")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Licencias offline de Audio Separator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    keygen = sub.add_parser("keygen", help="Crear par Ed25519")
    keygen.add_argument("--out-dir", default="./.license-keys")
    keygen.add_argument(
        "--write-public",
        action="store_true",
        help="Escribe la clave pública en licensing.py",
    )
    keygen.set_defaults(func=cmd_keygen)

    issue = sub.add_parser("issue", help="Firmar una licencia Premium")
    issue.add_argument("--private-key", required=True)
    issue.add_argument("--email", required=True)
    issue.add_argument("--plan", default=PLAN_PREMIUM)
    issue.add_argument("--days", type=int, default=0, help="Vencimiento en días; 0 = sin vencimiento")
    issue.add_argument("--exp", type=int, default=0, help="Vencimiento unix (opcional)")
    issue.add_argument("--sid", default="", help="Id de suscripción de Mercado Pago")
    issue.add_argument("--pend", type=int, default=0, help="Fin del período de cobro (unix)")
    issue.add_argument("--out", default="")
    issue.set_defaults(func=cmd_issue)

    verify = sub.add_parser("verify", help="Verificar una clave con la pública de la app")
    verify.add_argument("--key", required=True)
    verify.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
