const MP_API = "https://api.mercadopago.com";

export type MpPreapproval = {
  id: string;
  status: string;
  payer_email?: string;
  payer_id?: number | string;
  next_payment_date?: string;
  auto_recurring?: { transaction_amount?: number; currency_id?: string };
  init_point?: string;
  sandbox_init_point?: string;
};

export type MpAuthorizedPayment = {
  id: number | string;
  preapproval_id?: string;
  status?: string;
  payment?: { status?: string };
  debit_date?: string;
};

export async function createPreapproval(opts: {
  accessToken: string;
  email: string;
  amount: number;
  backUrl: string;
  reason: string;
  externalReference: string;
}): Promise<MpPreapproval> {
  const response = await fetch(`${MP_API}/preapproval`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${opts.accessToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      reason: opts.reason,
      external_reference: opts.externalReference,
      payer_email: opts.email,
      auto_recurring: {
        frequency: 1,
        frequency_type: "months",
        transaction_amount: opts.amount,
        currency_id: "ARS",
      },
      back_url: opts.backUrl,
      status: "pending",
    }),
  });
  if (!response.ok) {
    throw new Error("mp_preapproval_failed");
  }
  return (await response.json()) as MpPreapproval;
}

export async function fetchPreapproval(
  accessToken: string,
  id: string,
): Promise<MpPreapproval> {
  const response = await fetch(`${MP_API}/preapproval/${encodeURIComponent(id)}`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  if (!response.ok) throw new Error("mp_preapproval_fetch_failed");
  return (await response.json()) as MpPreapproval;
}

export async function fetchAuthorizedPayment(
  accessToken: string,
  id: string,
): Promise<MpAuthorizedPayment> {
  const response = await fetch(`${MP_API}/authorized_payments/${encodeURIComponent(id)}`, {
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  if (!response.ok) throw new Error("mp_authorized_payment_fetch_failed");
  return (await response.json()) as MpAuthorizedPayment;
}

export function periodEndFromPreapproval(pre: MpPreapproval, now: number): number {
  if (pre.next_payment_date) {
    const stamp = Date.parse(pre.next_payment_date);
    if (!Number.isNaN(stamp)) return Math.floor(stamp / 1000);
  }
  return now + 31 * 86400;
}

export function isRenewingStatus(status: string): boolean {
  return status === "authorized" || status === "pending";
}

export function isStoppedStatus(status: string): boolean {
  return status === "paused" || status === "cancelled" || status === "canceled";
}
