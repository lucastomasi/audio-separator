import { sendLicenseEmail, hashEmail } from "./email.ts";
import { issueLicense, parseKey } from "./license.ts";
import {
  createPreapproval,
  fetchAuthorizedPayment,
  fetchPreapproval,
  isRenewingStatus,
  isStoppedStatus,
  periodEndFromPreapproval,
} from "./mp.ts";
import { D1Store, type Store, type Subscriber } from "./store.ts";
import { verifyMercadoPagoSignature, webhookEventId } from "./webhook.ts";

export type Env = {
  DB: ConstructorParameters<typeof D1Store>[0];
  ASSETS?: { fetch: (request: Request) => Promise<Response> };
  MP_ACCESS_TOKEN: string;
  MP_WEBHOOK_SECRET: string;
  LICENSE_PRIVATE_KEY: string;
  RESEND_API_KEY: string;
  ADMIN_TOKEN: string;
  PREMIUM_ARS_AMOUNT: string;
  PREMIUM_USD_LABEL: string;
  GRACE_DAYS: string;
  PUBLIC_BASE_URL: string;
  DOWNLOAD_URL: string;
  RESEND_FROM: string;
  CONTACT_EMAIL: string;
  MP_MANAGE_URL: string;
  ONLINE_APP_URL?: string;
  MAGIC_SECRET?: string;
};

type Deps = {
  store: Store;
  now: () => number;
  fetchPreapproval: typeof fetchPreapproval;
  fetchAuthorizedPayment: typeof fetchAuthorizedPayment;
  createPreapproval: typeof createPreapproval;
  sendLicenseEmail: typeof sendLicenseEmail;
  importPrivateKey: (secret: string) => Promise<CryptoKey>;
};

const JSON_HEADERS = {
  "Content-Type": "application/json; charset=utf-8",
  "Cache-Control": "no-store",
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), { status, headers: JSON_HEADERS });
}

function clientIp(request: Request): string {
  return (
    request.headers.get("cf-connecting-ip") ||
    request.headers.get("x-forwarded-for") ||
    "unknown"
  );
}

function validEmail(value: string): boolean {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value);
}

async function readJson(request: Request): Promise<Record<string, unknown>> {
  try {
    const data = (await request.json()) as unknown;
    return data && typeof data === "object" ? (data as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function logSafe(event: string, extra: Record<string, string | number | boolean> = {}): void {
  console.log(JSON.stringify({ event, ...extra }));
}

export async function handleRequest(
  request: Request,
  env: Env,
  deps?: Partial<Deps>,
): Promise<Response> {
  const url = new URL(request.url);
  const store = deps?.store ?? new D1Store(env.DB);
  const now = deps?.now ?? (() => Math.floor(Date.now() / 1000));
  const mpFetchPre = deps?.fetchPreapproval ?? fetchPreapproval;
  const mpFetchPay = deps?.fetchAuthorizedPayment ?? fetchAuthorizedPayment;
  const mpCreate = deps?.createPreapproval ?? createPreapproval;
  const mail = deps?.sendLicenseEmail ?? sendLicenseEmail;
  const importKey =
    deps?.importPrivateKey ??
    (await import("./license.ts")).importPrivateKey;

  if (request.method === "GET" && url.pathname === "/health") {
    return json({ ok: true });
  }

  if (request.method === "GET" && url.pathname === "/config") {
    return json({
      price_ars: Number(env.PREMIUM_ARS_AMOUNT || "8250"),
      price_usd: env.PREMIUM_USD_LABEL || "5",
      download_url: env.DOWNLOAD_URL,
      contact_email: env.CONTACT_EMAIL,
      manage_url: env.MP_MANAGE_URL,
      online_url: env.ONLINE_APP_URL || "",
    });
  }

  if (request.method === "GET" && url.pathname === "/gestionar") {
    return Response.redirect(env.MP_MANAGE_URL || "https://www.mercadopago.com.ar/subscriptions", 302);
  }

  if (request.method === "POST" && url.pathname === "/checkout") {
    return checkout(request, env, store, now, mpCreate);
  }

  if (request.method === "POST" && url.pathname === "/webhooks/mercadopago") {
    return webhook(request, env, store, now, mpFetchPre, mpFetchPay, mail, importKey);
  }

  if (request.method === "POST" && url.pathname === "/license/refresh") {
    return refresh(request, env, store, now, importKey);
  }

  if (request.method === "POST" && url.pathname === "/license/restore") {
    return restore(request, env, store, now, mail);
  }

  if (request.method === "POST" && url.pathname === "/online/magic-link") {
    return magicLink(request, env, store, now);
  }

  if (url.pathname.startsWith("/admin/")) {
    return admin(request, env, store, now, importKey, mail);
  }

  if (env.ASSETS) return env.ASSETS.fetch(request);
  return json({ error: "not_found" }, 404);
}

async function rateLimited(
  store: Store,
  request: Request,
  bucket: string,
  now: number,
): Promise<boolean> {
  const ip = clientIp(request);
  const digest = await hashEmail(ip);
  return store.hitRateLimit(`${bucket}:${digest}`, 20, 60, now);
}

async function checkout(
  request: Request,
  env: Env,
  store: Store,
  now: () => number,
  mpCreate: typeof createPreapproval,
): Promise<Response> {
  if (await rateLimited(store, request, "checkout", now())) {
    return json({ error: "Demasiados intentos. Esperá un minuto." }, 429);
  }
  const body = await readJson(request);
  const email = String(body.email || "")
    .trim()
    .toLowerCase();
  if (!validEmail(email)) return json({ error: "Email inválido." }, 400);
  const amount = Number(env.PREMIUM_ARS_AMOUNT || "8250");
  const base = (env.PUBLIC_BASE_URL || "").replace(/\/$/, "");
  try {
    const pre = await mpCreate({
      accessToken: env.MP_ACCESS_TOKEN,
      email,
      amount,
      backUrl: `${base}/gracias.html`,
      reason: "Audio Separator Premium mensual",
      externalReference: email,
    });
    const stamp = now();
    await store.upsertSubscriber({
      id: String(pre.id),
      email,
      status: pre.status || "pending",
      payer_id: pre.payer_id != null ? String(pre.payer_id) : null,
      current_period_end: null,
      last_payment_id: null,
      license_key: null,
      created_at: stamp,
      updated_at: stamp,
    });
    logSafe("checkout_created", { sid: String(pre.id), email: await hashEmail(email) });
    const init = pre.init_point || pre.sandbox_init_point;
    if (!init) return json({ error: "Mercado Pago no devolvió el checkout." }, 502);
    return json({ ok: true, init_point: init, id: pre.id });
  } catch {
    logSafe("checkout_failed", { email: await hashEmail(email) });
    return json({ error: "No pude crear la suscripción en Mercado Pago." }, 502);
  }
}

async function webhook(
  request: Request,
  env: Env,
  store: Store,
  now: () => number,
  mpFetchPre: typeof fetchPreapproval,
  mpFetchPay: typeof fetchAuthorizedPayment,
  mail: typeof sendLicenseEmail,
  importKey: (secret: string) => Promise<CryptoKey>,
): Promise<Response> {
  const body = await readJson(request);
  const url = new URL(request.url);
  const dataId = String(
    (body.data as { id?: string } | undefined)?.id || url.searchParams.get("data.id") || "",
  );
  const topic = String(body.type || body.topic || url.searchParams.get("type") || "");
  const xSignature = request.headers.get("x-signature") || "";
  const xRequestId = request.headers.get("x-request-id") || "";
  const valid = await verifyMercadoPagoSignature({
    xSignature,
    xRequestId,
    dataId,
    secret: env.MP_WEBHOOK_SECRET,
  });
  if (!valid) {
    logSafe("webhook_bad_signature");
    return json({ error: "invalid_signature" }, 401);
  }

  const eventId = webhookEventId(topic || "unknown", dataId, xRequestId);
  if (await store.seenEvent(eventId)) {
    return json({ ok: true, duplicate: true });
  }

  // Acknowledge quickly; process before returning so D1 stays consistent in tests.
  try {
    await processWebhook({
      env,
      store,
      now: now(),
      topic,
      dataId,
      mpFetchPre,
      mpFetchPay,
      mail,
      importKey,
    });
    await store.rememberEvent(eventId, now());
  } catch {
    logSafe("webhook_process_failed", { topic });
    return json({ error: "process_failed" }, 500);
  }
  return json({ ok: true });
}

async function processWebhook(opts: {
  env: Env;
  store: Store;
  now: number;
  topic: string;
  dataId: string;
  mpFetchPre: typeof fetchPreapproval;
  mpFetchPay: typeof fetchAuthorizedPayment;
  mail: typeof sendLicenseEmail;
  importKey: (secret: string) => Promise<CryptoKey>;
}): Promise<void> {
  const topic = opts.topic;
  let preId = opts.dataId;
  let paymentId: string | null = null;

  if (topic === "subscription_authorized_payment" || topic === "authorized_payment") {
    const payment = await opts.mpFetchPay(opts.env.MP_ACCESS_TOKEN, opts.dataId);
    preId = String(payment.preapproval_id || "");
    paymentId = String(payment.id);
    const payStatus = String(payment.status || payment.payment?.status || "");
    if (payStatus && payStatus !== "processed" && payStatus !== "approved" && payStatus !== "authorized") {
      logSafe("payment_not_approved", { status: payStatus });
      return;
    }
  }

  if (!preId) return;
  const pre = await opts.mpFetchPre(opts.env.MP_ACCESS_TOKEN, preId);
  const email = String(pre.payer_email || "").trim().toLowerCase();
  const existing = await opts.store.getSubscriber(String(pre.id));
  const stamp = opts.now;
  const status = String(pre.status || existing?.status || "pending");

  if (isStoppedStatus(status)) {
    await opts.store.upsertSubscriber({
      id: String(pre.id),
      email: email || existing?.email || "",
      status,
      payer_id: pre.payer_id != null ? String(pre.payer_id) : existing?.payer_id ?? null,
      current_period_end: existing?.current_period_end ?? null,
      last_payment_id: paymentId || existing?.last_payment_id || null,
      license_key: existing?.license_key ?? null,
      created_at: existing?.created_at ?? stamp,
      updated_at: stamp,
    });
    logSafe("subscription_stopped", { status, sid: String(pre.id) });
    return;
  }

  if (!isRenewingStatus(status) && status !== "authorized") {
    await opts.store.upsertSubscriber({
      id: String(pre.id),
      email: email || existing?.email || "",
      status,
      payer_id: existing?.payer_id ?? null,
      current_period_end: existing?.current_period_end ?? null,
      last_payment_id: existing?.last_payment_id ?? null,
      license_key: existing?.license_key ?? null,
      created_at: existing?.created_at ?? stamp,
      updated_at: stamp,
    });
    return;
  }

  if (status !== "authorized") {
    await opts.store.upsertSubscriber({
      id: String(pre.id),
      email: email || existing?.email || "",
      status,
      payer_id: pre.payer_id != null ? String(pre.payer_id) : existing?.payer_id ?? null,
      current_period_end: existing?.current_period_end ?? null,
      last_payment_id: paymentId || existing?.last_payment_id || null,
      license_key: existing?.license_key ?? null,
      created_at: existing?.created_at ?? stamp,
      updated_at: stamp,
    });
    return;
  }

  const periodEnd = periodEndFromPreapproval(pre, stamp);
  const grace = Number(opts.env.GRACE_DAYS || "5");
  const privateKey = await opts.importKey(opts.env.LICENSE_PRIVATE_KEY);
  const issued = await issueLicense({
    email: email || existing?.email || "",
    sid: String(pre.id),
    periodEnd,
    graceDays: grace,
    privateKey,
    now: stamp,
  });
  await opts.store.upsertSubscriber({
    id: String(pre.id),
    email: issued.payload.email,
    status: "authorized",
    payer_id: pre.payer_id != null ? String(pre.payer_id) : existing?.payer_id ?? null,
    current_period_end: periodEnd,
    last_payment_id: paymentId || existing?.last_payment_id || null,
    license_key: issued.key,
    created_at: existing?.created_at ?? stamp,
    updated_at: stamp,
  });
  if (opts.env.RESEND_API_KEY && issued.payload.email) {
    try {
      await opts.mail({
        apiKey: opts.env.RESEND_API_KEY,
        from: opts.env.RESEND_FROM,
        to: issued.payload.email,
        licenseKey: issued.key,
        manageUrl: opts.env.MP_MANAGE_URL,
      });
    } catch {
      logSafe("email_failed", { email: await hashEmail(issued.payload.email) });
    }
  }
  logSafe("license_issued", { sid: String(pre.id), email: await hashEmail(issued.payload.email) });
}

async function refresh(
  request: Request,
  env: Env,
  store: Store,
  now: () => number,
  importKey: (secret: string) => Promise<CryptoKey>,
): Promise<Response> {
  if (await rateLimited(store, request, "refresh", now())) {
    return json({ error: "rate_limited" }, 429);
  }
  const body = await readJson(request);
  const key = String(body.key || "").trim();
  let payload: Record<string, unknown>;
  try {
    payload = parseKey(key).payload;
  } catch {
    return json({ error: "invalid_key" }, 400);
  }
  const sid = String(payload.sid || "");
  const email = String(payload.email || "").toLowerCase();
  const row = sid ? await store.getSubscriber(sid) : await store.getSubscriberByEmail(email);
  if (!row) return json({ ok: true, key });
  if (isStoppedStatus(row.status)) {
    return json({ ok: true, key, status: row.status, renew: false });
  }
  if (row.status !== "authorized" || !row.current_period_end) {
    return json({ ok: true, key: row.license_key || key, status: row.status });
  }
  const privateKey = await importKey(env.LICENSE_PRIVATE_KEY);
  const issued = await issueLicense({
    email: row.email,
    sid: row.id,
    periodEnd: row.current_period_end,
    graceDays: Number(env.GRACE_DAYS || "5"),
    privateKey,
    now: now(),
  });
  await store.upsertSubscriber({
    ...row,
    license_key: issued.key,
    updated_at: now(),
  });
  return json({ ok: true, key: issued.key, status: row.status });
}

async function hmacHex(secret: string, payload: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const sig = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(payload));
  return [...new Uint8Array(sig)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function b64url(bytes: Uint8Array): string {
  let text = "";
  bytes.forEach((b) => {
    text += String.fromCharCode(b);
  });
  return btoa(text).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/g, "");
}

async function magicLink(
  request: Request,
  env: Env,
  store: Store,
  now: () => number,
): Promise<Response> {
  if (await rateLimited(store, request, "magic", now())) {
    return json({ error: "Demasiados intentos. Esperá un minuto." }, 429);
  }
  const body = await readJson(request);
  const email = String(body.email || "")
    .trim()
    .toLowerCase();
  if (!validEmail(email)) return json({ error: "Email inválido." }, 400);
  const row = await store.getSubscriberByEmail(email);
  const online = (env.ONLINE_APP_URL || "").replace(/\/$/, "");
  const secret = env.MAGIC_SECRET || "";
  if (row?.status === "authorized" && online && secret && env.RESEND_API_KEY) {
    const py = `{"email":${JSON.stringify(email)},"exp":${now() + 900},"kind":"magic"}`;
    const packed = b64url(new TextEncoder().encode(py));
    const mac = await crypto.subtle.importKey(
      "raw",
      new TextEncoder().encode(secret),
      { name: "HMAC", hash: "SHA-256" },
      false,
      ["sign"],
    );
    const sig = new Uint8Array(
      await crypto.subtle.sign("HMAC", mac, new TextEncoder().encode(py)),
    );
    const token = `${packed}.${b64url(sig)}`;
    try {
      await fetch("https://api.resend.com/emails", {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.RESEND_API_KEY}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          from: env.RESEND_FROM,
          to: [email],
          subject: "Tu enlace para Audio Separator online",
          text:
            "Hola,\n\nEntrá a Audio Separator online con este enlace (vence en 15 minutos):\n\n" +
            `${online}/login/magic?token=${encodeURIComponent(token)}\n\n` +
            "Si no pediste esto, ignorá el mensaje.\n",
        }),
      });
    } catch {
      logSafe("magic_email_failed", { email: await hashEmail(email) });
    }
  }
  logSafe("magic_requested", { email: await hashEmail(email) });
  return json({
    ok: true,
    message: "Si hay una suscripción activa, mandamos un enlace a ese email.",
  });
}

async function restore(
  request: Request,
  env: Env,
  store: Store,
  now: () => number,
  mail: typeof sendLicenseEmail,
): Promise<Response> {
  if (await rateLimited(store, request, "restore", now())) {
    return json({ error: "Demasiados intentos. Esperá un minuto." }, 429);
  }
  const body = await readJson(request);
  const email = String(body.email || "")
    .trim()
    .toLowerCase();
  if (!validEmail(email)) return json({ error: "Email inválido." }, 400);
  const row = await store.getSubscriberByEmail(email);
  // Always the same answer so the endpoint does not reveal whether the email exists.
  if (row?.license_key && row.status === "authorized" && env.RESEND_API_KEY) {
    try {
      await mail({
        apiKey: env.RESEND_API_KEY,
        from: env.RESEND_FROM,
        to: email,
        licenseKey: row.license_key,
        manageUrl: env.MP_MANAGE_URL,
      });
    } catch {
      logSafe("restore_email_failed", { email: await hashEmail(email) });
    }
  }
  logSafe("restore_requested", { email: await hashEmail(email) });
  return json({
    ok: true,
    message: "Si hay una suscripción activa, reenviamos la clave a ese email.",
  });
}

async function admin(
  request: Request,
  env: Env,
  store: Store,
  now: () => number,
  importKey: (secret: string) => Promise<CryptoKey>,
  mail: typeof sendLicenseEmail,
): Promise<Response> {
  const token = request.headers.get("authorization") || "";
  if (token !== `Bearer ${env.ADMIN_TOKEN}` || !env.ADMIN_TOKEN) {
    return json({ error: "unauthorized" }, 401);
  }
  const url = new URL(request.url);
  if (request.method === "GET" && url.pathname === "/admin/subscribers") {
    const rows = await store.listSubscribers();
    return json({
      subscribers: rows.map((row: Subscriber) => ({
        id: row.id,
        email: row.email,
        status: row.status,
        current_period_end: row.current_period_end,
        updated_at: row.updated_at,
      })),
    });
  }
  if (request.method === "POST" && url.pathname === "/admin/issue") {
    const body = await readJson(request);
    const email = String(body.email || "")
      .trim()
      .toLowerCase();
    if (!validEmail(email)) return json({ error: "Email inválido." }, 400);
    const days = Number(body.days || 31);
    const sid = String(body.sid || `manual-${now()}`);
    const periodEnd = now() + Math.max(1, days) * 86400;
    const privateKey = await importKey(env.LICENSE_PRIVATE_KEY);
    const issued = await issueLicense({
      email,
      sid,
      periodEnd,
      graceDays: Number(env.GRACE_DAYS || "5"),
      privateKey,
      now: now(),
    });
    await store.upsertSubscriber({
      id: sid,
      email,
      status: "authorized",
      payer_id: null,
      current_period_end: periodEnd,
      last_payment_id: null,
      license_key: issued.key,
      created_at: now(),
      updated_at: now(),
    });
    if (body.send_email && env.RESEND_API_KEY) {
      await mail({
        apiKey: env.RESEND_API_KEY,
        from: env.RESEND_FROM,
        to: email,
        licenseKey: issued.key,
        manageUrl: env.MP_MANAGE_URL,
      });
    }
    logSafe("admin_issue", { email: await hashEmail(email) });
    return json({ ok: true, key: issued.key, sid });
  }
  return json({ error: "not_found" }, 404);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    return handleRequest(request, env);
  },
};
