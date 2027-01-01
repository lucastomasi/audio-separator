/** Ed25519 license keys in the exact format licensing.py verifies. */

export const KEY_PREFIX = "AS1";

export type LicensePayload = {
  v: number;
  email: string;
  plan: string;
  iat: number;
  exp: number | null;
  sid?: string;
  pend?: number;
};

const PKCS8_PREFIX = hexToBytes("302e020100300506032b657004220420");

export function canonicalPayload(payload: Record<string, unknown>): string {
  const keys = Object.keys(payload).sort();
  const ordered: Record<string, unknown> = {};
  for (const key of keys) {
    const value = payload[key];
    if (value !== undefined) ordered[key] = value;
  }
  return JSON.stringify(ordered);
}

export function b64urlEncode(raw: Uint8Array): string {
  let bin = "";
  for (const byte of raw) bin += String.fromCharCode(byte);
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

export function b64urlDecode(text: string): Uint8Array {
  const pad = "=".repeat((4 - (text.length % 4)) % 4);
  const b64 = text.replace(/-/g, "+").replace(/_/g, "/") + pad;
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function b64decode(text: string): Uint8Array {
  const bin = atob(text.trim());
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function encodeKey(payload: Record<string, unknown>, signature: Uint8Array): string {
  const canonical = new TextEncoder().encode(canonicalPayload(payload));
  return `${KEY_PREFIX}.${b64urlEncode(canonical)}.${b64urlEncode(signature)}`;
}

export async function importPrivateKey(secret: string): Promise<CryptoKey> {
  const trimmed = secret.trim();
  let raw: Uint8Array;
  if (trimmed.includes("BEGIN")) {
    raw = pemToPkcs8(trimmed);
    return crypto.subtle.importKey("pkcs8", raw, { name: "Ed25519" }, false, ["sign"]);
  }
  raw = b64decode(trimmed);
  if (raw.length === 32) {
    const pkcs8 = new Uint8Array(PKCS8_PREFIX.length + 32);
    pkcs8.set(PKCS8_PREFIX, 0);
    pkcs8.set(raw, PKCS8_PREFIX.length);
    return crypto.subtle.importKey("pkcs8", pkcs8, { name: "Ed25519" }, false, ["sign"]);
  }
  if (raw.length === 64) {
    const seed = raw.slice(0, 32);
    const pkcs8 = new Uint8Array(PKCS8_PREFIX.length + 32);
    pkcs8.set(PKCS8_PREFIX, 0);
    pkcs8.set(seed, PKCS8_PREFIX.length);
    return crypto.subtle.importKey("pkcs8", pkcs8, { name: "Ed25519" }, false, ["sign"]);
  }
  return crypto.subtle.importKey("pkcs8", raw, { name: "Ed25519" }, false, ["sign"]);
}

export async function signPayload(
  payload: Record<string, unknown>,
  privateKey: CryptoKey,
): Promise<string> {
  const canonical = new TextEncoder().encode(canonicalPayload(payload));
  const signature = new Uint8Array(
    await crypto.subtle.sign({ name: "Ed25519" }, privateKey, canonical),
  );
  return encodeKey(payload, signature);
}

export async function issueLicense(opts: {
  email: string;
  sid: string;
  periodEnd: number;
  graceDays: number;
  privateKey: CryptoKey;
  now?: number;
}): Promise<{ key: string; payload: LicensePayload }> {
  const now = opts.now ?? Math.floor(Date.now() / 1000);
  const payload: LicensePayload = {
    v: 1,
    email: opts.email.trim().toLowerCase(),
    plan: "premium",
    iat: now,
    pend: opts.periodEnd,
    exp: opts.periodEnd + opts.graceDays * 86400,
    sid: opts.sid,
  };
  const key = await signPayload(payload as unknown as Record<string, unknown>, opts.privateKey);
  return { key, payload };
}

export function parseKey(licenseKey: string): {
  payload: Record<string, unknown>;
  payloadRaw: Uint8Array;
  signature: Uint8Array;
} {
  const text = (licenseKey || "").trim().replace(/\s+/g, "");
  const parts = text.split(".");
  if (parts.length !== 3 || parts[0] !== KEY_PREFIX) {
    throw new Error("formato");
  }
  const payloadRaw = b64urlDecode(parts[1]);
  const signature = b64urlDecode(parts[2]);
  const payload = JSON.parse(new TextDecoder().decode(payloadRaw)) as Record<string, unknown>;
  if (canonicalPayload(payload) !== new TextDecoder().decode(payloadRaw)) {
    throw new Error("alterada");
  }
  return { payload, payloadRaw, signature };
}

function pemToPkcs8(pem: string): Uint8Array {
  const body = pem
    .replace(/-----BEGIN [^-]+-----/g, "")
    .replace(/-----END [^-]+-----/g, "")
    .replace(/\s+/g, "");
  return b64decode(body);
}

function hexToBytes(hex: string): Uint8Array {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}
