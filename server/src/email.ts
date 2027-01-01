export async function sendLicenseEmail(opts: {
  apiKey: string;
  from: string;
  to: string;
  licenseKey: string;
  manageUrl: string;
}): Promise<void> {
  const response = await fetch("https://api.resend.com/emails", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${opts.apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      from: opts.from,
      to: [opts.to],
      subject: "Tu clave Premium de Audio Separator",
      text:
        "Hola,\n\n" +
        "Esta es tu clave Premium de Audio Separator:\n\n" +
        opts.licenseKey +
        "\n\n" +
        "Abrí la app → Ajustes → Licencia → pegá la clave → Activar licencia.\n" +
        "La clave se valida en tu Mac. Si hay internet, se renueva sola.\n\n" +
        "Gestionar o cancelar la suscripción: " +
        opts.manageUrl +
        "\n\n" +
        "Si no pediste esto, ignorá el mensaje.\n",
    }),
  });
  if (!response.ok) {
    throw new Error("resend_failed");
  }
}

export async function hashEmail(email: string): Promise<string> {
  const digest = await crypto.subtle.digest(
    "SHA-256",
    new TextEncoder().encode(email.trim().toLowerCase()),
  );
  return [...new Uint8Array(digest)]
    .slice(0, 6)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}
