import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import {
  canonicalPayload,
  importPrivateKey,
  parseKey,
  signPayload,
} from "../src/license.ts";

const root = join(dirname(fileURLToPath(import.meta.url)), "../..");
const vector = JSON.parse(
  readFileSync(join(root, "tests/fixtures/license_vector.json"), "utf8"),
);

describe("license signing test vector", () => {
  it("matches the Python canonical payload and key", async () => {
    assert.equal(canonicalPayload(vector.payload), vector.canonical);
    const privateKey = await importPrivateKey(vector.private_key_b64);
    const key = await signPayload(vector.payload, privateKey);
    assert.equal(key, vector.key);
    const parsed = parseKey(key);
    assert.equal(parsed.payload.email, "ana@example.com");
    assert.equal(parsed.payload.sid, "preapproval-test-001");
  });
});
