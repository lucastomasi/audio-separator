# Audio Separator online (VPS)

Versión web multi-usuario para el VPS Linux del owner (Ubuntu, Docker, x86_64, **sin GPU**).
La app de Mac no cambia. Este servicio es solo para suscriptores Premium.

El contenedor escucha en `127.0.0.1:7860`. Cloudflare Tunnel publica HTTPS. No abras puertos nuevos.

## Qué corre online

- Entrar con email + clave Premium (Ed25519, sin vencer). Cookie de sesión `HttpOnly` + `Secure`.
- Subir canción (máx. 50 MB, 8 min), recortar, YouTube (si YouTube bloquea el VPS, se pide subir el archivo).
- Separar voz/instrumental y 4 stems, Convertir (`.pth` / `.index` propios, biblioteca por usuario), Unir, Cambiar letra, Acordes.
- Un trabajo pesado a la vez. Se muestra puesto en cola y ETA. Tope: 20 trabajos por usuario por día.
- Archivos en `/data/users/<id>`, se borran a las 24 h.

Apagado online: Entrenar, Generar canción (ACE-Step), VoiceStudio.

## 1. En el VPS

```bash
sudo mkdir -p /opt/audioseparator/data /opt/audioseparator/models
sudo chown -R "$USER":"$USER" /opt/audioseparator
cd /opt/audioseparator
git clone https://github.com/lucastomasi/audio-separator.git src
# Cuando exista el merge de online, usá main. Mientras, la rama del PR online.
cd src
```

Copiá compose y armá el `.env` (no lo subas a git):

```bash
cp docker-compose.yml /opt/audioseparator/docker-compose.yml
# El build usa el contexto del repo:
#   docker compose -f /opt/audioseparator/docker-compose.yml --project-directory /opt/audioseparator/src up -d --build
```

`/opt/audioseparator/.env`:

```bash
AUDIO_SEPARATOR_SESSION_SECRET=cambiame-por-un-secreto-largo
AUDIO_SEPARATOR_COOKIE_SECURE=1
AUDIO_SEPARATOR_LICENSE_SERVER=https://audio-separator.lucas-tomasi.workers.dev
AUDIO_SEPARATOR_CHECKOUT_URL=https://audio-separator.lucas-tomasi.workers.dev/#suscribirme
# Opcional, el mismo valor que el Worker:
# AUDIO_SEPARATOR_MAGIC_SECRET=
TUNNEL_TOKEN=el-token-del-tunel-cloudflare
```

`PUBLIC_KEY_B64` ya está en `licensing.py`. No hace falta la clave privada en el VPS.

## 2. Túnel Cloudflare

1. En Zero Trust → Networks → Tunnels, creá un túnel `audiosep`.
2. Public hostname: el dominio (p. ej. `online.tudominio.com`) → `http://audiosep-app:7860`.
3. Copiá el token a `TUNNEL_TOKEN`.

El compose no publica nada fuera de loopback. cloudflared habla con `audiosep-app` por la red `audiosep-net`.

Si el hostname del túnel apunta a `http://127.0.0.1:7860`, cloudflared tiene que usar `network_mode: host`. El compose por defecto usa la red propia y el nombre `audiosep-app`.

## 3. Arranque

```bash
cd /opt/audioseparator/src
docker compose -f /opt/audioseparator/docker-compose.yml --project-directory . up -d --build
```

La primera vez baja modelos UVR/RVC al volumen `/models` (no van en la imagen). Puede tardar.

Salud:

```bash
curl -fsS http://127.0.0.1:7860/health
docker compose -f /opt/audioseparator/docker-compose.yml ps
```

## 4. Límites

| Recurso | Valor |
|---|---|
| CPU | `cpus: 6` |
| RAM | `mem_limit: 6g` |
| Hilos torch/OMP | 6 (`AUDIO_SEPARATOR_CPU_THREADS`) |
| Cola | 1 trabajo pesado global |
| Tope diario | 20 trabajos / usuario (`AUDIO_SEPARATOR_DAILY_JOBS`) |
| Timeout | 25 min (`AUDIO_SEPARATOR_JOB_TIMEOUT`) |
| Archivos | 24 h (`AUDIO_SEPARATOR_FILE_TTL`) |
| Subida | 50 MB, 8 min |

El VPS comparte 12 vCPU / 15 GB con otros servicios. No subas estos topes sin mirar `docker stats`.

## 5. Logs (sin audio)

```bash
docker logs -f audiosep-app
docker logs -f audiosep-cloudflared
```

Los logs no deben incluir rutas de canciones ni el contenido. Si ves un path de usuario, es un bug.

## 6. Actualizar

```bash
cd /opt/audioseparator/src
git pull
docker compose -f /opt/audioseparator/docker-compose.yml --project-directory . up -d --build
```

Los volúmenes `/opt/audioseparator/data` y `/opt/audioseparator/models` se conservan.

## 7. Landing

En la landing del Worker, el botón **Usar online** apunta a `ONLINE_APP_URL`.
Configuralo en `server/wrangler.toml` y volvé a desplegar el Worker.

Enlace mágico (opcional): `POST /online/magic-link` en el Worker manda un mail con Resend.
El VPS valida `AUDIO_SEPARATOR_MAGIC_SECRET` (mismo valor que el secreto del Worker).

## 8. Secretos

| Variable | Dónde | Para qué |
|---|---|---|
| `AUDIO_SEPARATOR_SESSION_SECRET` | VPS `.env` | Firmar la cookie |
| `TUNNEL_TOKEN` | VPS `.env` | cloudflared |
| `AUDIO_SEPARATOR_MAGIC_SECRET` | VPS + Worker | Enlace mágico |
| `ONLINE_APP_URL` | Worker | Landing y mails |
| `LICENSE_PRIVATE_KEY` | Solo Worker / Mac del owner | Emitir claves. **Nunca en el VPS.** |
