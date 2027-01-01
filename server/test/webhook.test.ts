import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { handleRequest, type Env } from "../src/index.ts";
import { MemoryStore } from "../src/store.ts";
import {
  canonicalManifest,
  hmacSha256Hex,
  verifyMercadoPagoSignature,
} from "../src/webhook.ts";

const SECRET = "mp-webhook-test-secret";

async function signedHeaders(dataId: string, requestId: string, ts = "1700000000") {
  const manifest = canonicalManifest(dataId, requestId, ts);
  const v1 = await hmacSha256Hex(SECRET, manifest);
  return {
    "x-signature": `ts=${ts},v1=${v1}`,
    "x-request-id": requestId,
    "content-type": "application/json",
  };
}

function env(): Env {
  return {
    DB: {} as Env["DB"],
    MP_ACCESS_TOKEN: "TEST",
    MP_WEBHOOK_SECRET: SECRET,
    LICENSE_PRIVATE_KEY: "nWGxne/9WmC6hEr0kuwsxERJxWl7MmkZcDusAxyuf2A=",
    RESEND_API_KEY: "re_test",
    ADMIN_TOKEN: "admin-test",
    PREMIUM_ARS_AMOUNT: "8250",
    PREMIUM_USD_LABEL: "5",
    GRACE_DAYS: "5",
    PUBLIC_BASE_URL: "https://example.test",
    DOWNLOAD_URL: "https://example.test/app.dmg",
    RESEND_FROM: "Audio Separator <licencias@example.test>",
    CONTACT_EMAIL: "hola@example.test",
    MP_MANAGE_URL: "https://www.mercadopago.com.ar/subscriptions",
  };
}

describe("Mercado Pago webhook signature", () => {
  it("accepts a valid x-signature and rejects a forged one", async () => {
    const dataId = "abc123";
    const requestId = "req-1";
    const ts = "1700000000";
    const manifest = canonicalManifest(dataId, requestId, ts);
    const v1 = await hmacSha256Hex(SECRET, manifest);
    assert.equal(
      await verifyMercadoPagoSignature({
        xSignature: `ts=${ts},v1=${v1}`,
        xRequestId: requestId,
        dataId,
        secret: SECRET,
      }),
      true,
    );
    assert.equal(
      await verifyMercadoPagoSignature({
        xSignature: `ts=${ts},v1=${"00".repeat(32)}`,
        xRequestId: requestId,
        dataId,
        secret: SECRET,
      }),
      false,
    );
  });

  it("rejects unsigned webhook posts", async () => {
    const store = new MemoryStore();
    const request = new Request("https://example.test/webhooks/mercadopago", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        type: "subscription_preapproval",
        data: { id: "pre-1" },
      }),
    });
    const response = await handleRequest(request, env(), { store, now: () => 1700000100 });
    assert.equal(response.status, 401);
  });
});

describe("webhook idempotency and licensing", () => {
  it("issues a key once and ignores the duplicate delivery", async () => {
    const store = new MemoryStore();
    const mails: string[] = [];
    const deps = {
      store,
      now: () => 1_700_000_100,
      fetchPreapproval: async () => ({
        id: "pre-1",
        status: "authorized",
        payer_email: "ana@example.com",
        next_payment_date: "2023-12-15T00:00:00.000Z",
      }),
      fetchAuthorizedPayment: async () => ({
        id: 99,
        preapproval_id: "pre-1",
        status: "processed",
      }),
      sendLicenseEmail: async (opts: { licenseKey: string }) => {
        mails.push(opts.licenseKey);
      },
    };
    const headers = await signedHeaders("pre-1", "req-dup");
    const body = JSON.stringify({
      type: "subscription_preapproval",
      data: { id: "pre-1" },
    });
    const first = await handleRequest(
      new Request("https://example.test/webhooks/mercadopago", {
        method: "POST",
        headers,
        body,
      }),
      env(),
      deps,
    );
    assert.equal(first.status, 200);
    const stored = await store.getSubscriber("pre-1");
    assert.ok(stored?.license_key?.startsWith("AS1."));
    assert.equal(mails.length, 1);

    const second = await handleRequest(
      new Request("https://example.test/webhooks/mercadopago", {
        method: "POST",
        headers,
        body,
      }),
      env(),
      deps,
    );
    const payload = (await second.json()) as { duplicate?: boolean };
    assert.equal(payload.duplicate, true);
    assert.equal(mails.length, 1);
  });

  it("stops renewing when the subscription is paused", async () => {
    const store = new MemoryStore();
    await store.upsertSubscriber({
      id: "pre-2",
      email: "ana@example.com",
      status: "authorized",
      payer_id: null,
      current_period_end: 1_700_100_000,
      last_payment_id: "1",
      license_key: "AS1.old",
      created_at: 1,
      updated_at: 1,
    });
    const headers = await signedHeaders("pre-2", "req-pause");
    const response = await handleRequest(
      new Request("https://example.test/webhooks/mercadopago", {
        method: "POST",
        headers,
        body: JSON.stringify({
          type: "subscription_preapproval",
          data: { id: "pre-2" },
        }),
      }),
      env(),
      {
        store,
        now: () => 1_700_000_200,
        fetchPreapproval: async () => ({
          id: "pre-2",
          status: "paused",
          payer_email: "ana@example.com",
        }),
      },
    );
    assert.equal(response.status, 200);
    const stored = await store.getSubscriber("pre-2");
    assert.equal(stored?.status, "paused");
    assert.equal(stored?.license_key, "AS1.old");
  });
});
