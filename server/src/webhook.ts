/** Mercado Pago x-signature validation (HMAC-SHA256). */

export function parseSignatureHeader(header: string): { ts: string; v1: string } {
  const parts: Record<string, string> = {};
  for (const chunk of (header || "").split(",")) {
    const idx = chunk.indexOf("=");
    if (idx === -1) continue;
    parts[chunk.slice(0, idx).trim()] = chunk.slice(idx + 1).trim();
  }
  return { ts: parts.ts || "", v1: parts.v1 || "" };
}

export function canonicalManifest(dataId: string, requestId: string, ts: string): string {
  const pieces: string[] = [];
  if (dataId) pieces.push(`id:${dataId.toLowerCase()}`);
  if (requestId) pieces.push(`request-id:${requestId}`);
  if (ts) pieces.push(`ts:${ts}`);
  return pieces.join(";") + ";";
}

export async function hmacSha256Hex(secret: string, message: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sig = new Uint8Array(
    await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(message)),
  );
  return [...sig].map((b) => b.toString(16).padStart(2, "0")).join("");
}

export function timingSafeEqualHex(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

export async function verifyMercadoPagoSignature(opts: {
  xSignature: string;
  xRequestId: string;
  dataId: string;
  secret: string;
}): Promise<boolean> {
  const { ts, v1 } = parseSignatureHeader(opts.xSignature);
  if (!ts || !v1 || !opts.secret) return false;
  const manifest = canonicalManifest(opts.dataId, opts.xRequestId, ts);
  const expected = await hmacSha256Hex(opts.secret, manifest);
  return timingSafeEqualHex(expected, v1.toLowerCase());
}

export function webhookEventId(topic: string, dataId: string, requestId: string): string {
  return `${topic}:${dataId}:${requestId || "none"}`;
}
