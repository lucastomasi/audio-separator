# Vender Audio Separator

Guía para desplegar cobro, licencias, landing y el DMG. La App sigue siendo local:
el servidor solo crea la suscripción de Mercado Pago, firma la clave y la manda por email.

Owner: Mercado Pago Argentina, ARS, Premium = USD 5 / mes cobrado como monto fijo en ARS.
Sin Apple Developer ID: el `.app` va firmado ad-hoc.

La clave privada Ed25519 **no** se commitea. Vive en el Mac del owner y se carga como
secreto `LICENSE_PRIVATE_KEY`. `licensing.PUBLIC_KEY_B64` ya tiene la clave pública real:
no la cambies.

## 0. Qué hay en el repo

| Pieza | Dónde |
|---|---|
| App + licencias de suscripción | `licensing.py`, Ajustes → Licencia |
| Worker + D1 + landing | `server/` |
| Build DMG chico (modelos al primer uso) | `scripts/build_release.sh` |
| Subir DMG a GitHub Releases | `scripts/upload_github_release.sh` |
| Auditoría de licencias | `NOTICE.md` y Ajustes → Acerca de |

URL de producción por defecto (cambiala cuando Cloudflare te dé el host real):

- Checkout / landing: `https://audio-separator.lucas-tomasi.workers.dev/#suscribirme`
- Servidor de licencias: `https://audio-separator.lucas-tomasi.workers.dev`

En la App se pisan con `AUDIO_SEPARATOR_CHECKOUT_URL` y `AUDIO_SEPARATOR_LICENSE_SERVER`.
Después del primer `wrangler deploy`, copiá la URL `*.workers.dev` (o el dominio propio)
a `licensing.DEFAULT_CHECKOUT_URL`, `licensing.DEFAULT_LICENSE_SERVER` y
`server/wrangler.toml` → `PUBLIC_BASE_URL`, y volvé a armar el DMG.

## 1. Precio en ARS (USD 5)

El cobro **no** es en dólares. Mercado Pago Argentina cobra `PREMIUM_ARS_AMOUNT` pesos
por mes. El default `8250` es ~USD 5 a ~1650 ARS/USD (referencia dic 2026).

Para actualizarlo:

1. Mirá el dólar (oficial o el que uses para precio).
2. `ARS = round(5 * cotización)` (podés redondear a un número lindo).
3. Editá `PREMIUM_ARS_AMOUNT` en `server/wrangler.toml`.
4. `cd server && npx wrangler deploy`
5. La landing lee `/config` y muestra el monto nuevo. Las suscripciones **ya creadas**
   siguen con el monto de Mercado Pago hasta que las actualices allá o el comprador
   vuelva a suscribirse.

## 2. Cloudflare: Worker + D1

Hace falta una cuenta Cloudflare y Node 20+.

```bash
cd server
npx wrangler login
npx wrangler d1 create audio-separator
```

Copiá el `database_id` que imprime el comando a `server/wrangler.toml`
(`REEMPLAZAR_CON_EL_ID_DE_D1`).

```bash
npx wrangler d1 migrations apply audio-separator --remote
```

Secretos (nunca van a git):

```bash
npx wrangler secret put MP_ACCESS_TOKEN
npx wrangler secret put MP_WEBHOOK_SECRET
npx wrangler secret put LICENSE_PRIVATE_KEY
npx wrangler secret put RESEND_API_KEY
npx wrangler secret put ADMIN_TOKEN
```

`LICENSE_PRIVATE_KEY`: el seed Ed25519 en base64 (32 bytes) **o** el PEM PKCS8.
Tiene que ser el par de `PUBLIC_KEY_B64`. En el Mac del owner, si tenés
`~/.audio-separator-keys/license_private.b64`, pegá ese valor.

`ADMIN_TOKEN`: una cadena larga al azar. Sirve para:

```bash
curl -H "Authorization: Bearer $ADMIN_TOKEN" \
  https://TU-WORKER/admin/subscribers

curl -X POST -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"email":"cliente@ejemplo.com","days":31,"send_email":true}' \
  https://TU-WORKER/admin/issue
```

Variables públicas (editables en `wrangler.toml`):

- `PUBLIC_BASE_URL` — URL https del Worker o dominio
- `DOWNLOAD_URL` — DMG en GitHub Release o R2
- `RESEND_FROM` — remitente verificado, ej. `Audio Separator <licencias@tudominio.com>`
- `CONTACT_EMAIL`
- `PREMIUM_ARS_AMOUNT`

```bash
npx wrangler deploy
```

Anotá la URL. Probalo: `curl https://TU-WORKER/health`

## 3. Mercado Pago

1. Entrá a [Tus integraciones](https://www.mercadopago.com.ar/developers/panel/app).
2. Creá una aplicación (Checkout / suscripciones). País: Argentina.
3. Copiá el **Access Token** de prueba → `MP_ACCESS_TOKEN` (sandbox).
4. En Webhooks, URL:
   `https://TU-WORKER/webhooks/mercadopago`
   Temas: `subscription_preapproval` y `subscription_authorized_payment`
   (si el panel usa otros nombres, activá Suscripciones / Planes y pagos autorizados).
5. Copiá el **secreto de firma** → `MP_WEBHOOK_SECRET`.
6. Creá usuarios de prueba (vendedor y comprador) en el panel.

La App de escritorio abre la landing. La landing pide email y `POST /checkout`.
El Worker crea un `preapproval` (`status: pending`) y redirige al `init_point`.

### Compra de prueba (sandbox)

1. `PREMIUM_ARS_AMOUNT` puede quedar en 8250.
2. En la landing, usá el **email del comprador de prueba**.
3. Pagá con una tarjeta de prueba de Mercado Pago.
4. El webhook tiene que devolver 200. Logs: `npx wrangler tail` (sin emails en claro).
5. Tiene que llegar el mail de Resend con una clave `AS1.…`
6. En la App: Ajustes → Licencia → Activar.

Si el mail no llega: spam, dominio de Resend, o `RESEND_FROM`.

## 4. Resend

1. Cuenta en [resend.com](https://resend.com).
2. Agregá tu dominio y los DNS (SPF, DKIM) que pide Resend.
3. Cuando el dominio esté verificado, poné `RESEND_FROM` con ese dominio.
4. API key → secreto `RESEND_API_KEY`.

Sin dominio verificado, Resend solo deja mandar al email de la cuenta (sirve para una prueba).

## 5. DMG en el Mac del owner

Disco en el Mac de **build**: ~10 GB libres (venvs + `.app` + DMG).
Disco en el Mac del **comprador**:

- ~3 GB para la App sin modelos
- ~8 GB libres recomendados (App + UVR/RVC + TTS/ASR base)
- ~15 GB o más si instala Generar canción (ACE-Step)

```bash
# en el Mac Intel / Rosetta, con .venv y .venv-vc listos
./scripts/build_release.sh
./scripts/upload_github_release.sh v2.0.0
```

El DMG **no** trae modelos. Primera vez del comprador:

1. Clic derecho → **Abrir**
2. Ajustes → Instalación → **Completar instalación**

Actualizá `DOWNLOAD_URL` al asset del release.

Firma: sin `AUDIO_SEPARATOR_SIGN_IDENTITY` el script usa ad-hoc (`sign_macos.sh`).

## 6. Pasar a producción

1. Access Token **de producción** → `MP_ACCESS_TOKEN`.
2. Webhook de producción con la misma URL y el secreto de producción.
3. `PUBLIC_BASE_URL` y defaults de `licensing.py` con el host real.
4. `npx wrangler deploy`
5. Una compra real de monto bajo o el monto publicado, y un restore por email.
6. Recién ahí publicá el link de descarga.

## 7. Secretos (resumen)

| Secreto | Para qué |
|---|---|
| `MP_ACCESS_TOKEN` | Crear preapproval y leer pagos |
| `MP_WEBHOOK_SECRET` | Validar `x-signature` |
| `LICENSE_PRIVATE_KEY` | Firmar claves Ed25519 |
| `RESEND_API_KEY` | Mandar la clave |
| `ADMIN_TOKEN` | Listar suscriptores / emitir clave manual |

Nunca pongas estos valores en git, en la App, ni en logs.

## 8. Tests

```bash
.venv/bin/python -m unittest discover -s tests -q
cd server && npm test
```
