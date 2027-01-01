async function loadConfig() {
  try {
    const response = await fetch("/config");
    if (!response.ok) return;
    const data = await response.json();
    if (data.price_ars) document.getElementById("ars").textContent = String(data.price_ars);
    if (data.price_usd) document.getElementById("usd").textContent = String(data.price_usd);
    if (data.download_url) document.getElementById("download-btn").href = data.download_url;
    const online = document.getElementById("online-btn");
    if (online) online.href = data.online_url || "#";
    if (data.contact_email) {
      const contact = document.getElementById("contact");
      contact.href = "mailto:" + data.contact_email;
      contact.textContent = data.contact_email;
    }
  } catch (_err) {
    /* landing still works with the defaults in HTML */
  }
}

document.getElementById("checkout-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const email = document.getElementById("email").value.trim();
  const msg = document.getElementById("checkout-msg");
  msg.textContent = "Creando la suscripción…";
  try {
    const response = await fetch("/checkout", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    });
    const data = await response.json();
    if (!response.ok || !data.init_point) {
      msg.textContent = data.error || "No pude abrir Mercado Pago.";
      return;
    }
    window.location.href = data.init_point;
  } catch (_err) {
    msg.textContent = "No hay conexión con el servidor de pagos.";
  }
});

loadConfig();
