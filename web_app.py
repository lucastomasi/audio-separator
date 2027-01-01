#!/usr/bin/env python3
"""Online multi-user Audio Separator. Bind loopback; TLS is cloudflared."""
from __future__ import annotations

import os
import sys
import traceback
from urllib.parse import parse_qs, urlparse

# Web mode before importing the Gradio app.
os.environ.setdefault("AUDIO_SEPARATOR_MODE", "web")
os.environ.setdefault("AUDIO_SEPARATOR_HOST", "0.0.0.0")
os.environ.setdefault("AUDIO_SEPARATOR_DATA", "/data")
os.environ.setdefault("AUDIO_SEPARATOR_MODELS", "/models")
os.environ.setdefault("HF_HUB_OFFLINE", "0")

from cpu_threads import apply_thread_env  # noqa: E402

apply_thread_env()


PUBLIC_PREFIXES = (
    "/login",
    "/logout",
    "/health",
    "/pwa/",
    "/apple-touch-icon",
    "/favicon",
    "/sw.js",
    "/assets/",
    "/static/",
    "/gradio_api/startup-events",
    "/gradio_api/heartbeat",
    "/theme.css",
    "/manifest.json",
)


def _json(data, status=200):
    from starlette.responses import JSONResponse

    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store"})


def _html(body, status=200, headers=None):
    from starlette.responses import HTMLResponse

    extra = {"Cache-Control": "no-store"}
    if headers:
        extra.update(headers)
    return HTMLResponse(body, status_code=status, headers=extra)


def _redirect(location, headers=None):
    from starlette.responses import RedirectResponse

    extra = {"Cache-Control": "no-store"}
    if headers:
        extra.update(headers)
    return RedirectResponse(location, status_code=303, headers=extra)


def _is_public(path: str) -> bool:
    if path in {"/login", "/logout", "/health", "/login/magic", "/theme.css"}:
        return True
    return any(path == prefix or path.startswith(prefix) for prefix in PUBLIC_PREFIXES)


def _file_allowed(path: str, user) -> bool:
    if not path:
        return True
    real = os.path.realpath(path)
    from app_env import models_dir, package_dir, server_data_dir
    from web_context import user_root

    allowed = [
        os.path.realpath(package_dir()),
        os.path.realpath(models_dir()),
        os.path.realpath(os.path.join(package_dir(), "pwa")),
        os.path.realpath(os.path.join(package_dir(), "assets")),
    ]
    demo = os.path.join(package_dir(), "test.mp3")
    if os.path.isfile(demo):
        allowed.append(os.path.realpath(demo))
    if user is not None:
        allowed.append(os.path.realpath(user_root(server_data_dir(), user.user_id)))
    for root in allowed:
        try:
            if os.path.commonpath([real, root]) == root:
                # Package tree: only static assets, never source or other users.
                if root == os.path.realpath(package_dir()):
                    rel = os.path.relpath(real, root).replace("\\", "/")
                    if rel.startswith(("pwa/", "assets/")) or rel in {
                        "test.mp3",
                        "NOTICE.md",
                    }:
                        return True
                    if real == os.path.realpath(demo):
                        return True
                    return False
                return True
        except ValueError:
            continue
    return False


class WebGate:
    """Session gate, login routes, per-user file isolation, no audio logs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        from starlette.requests import Request
        from starlette.responses import Response

        request = Request(scope, receive)
        path = request.url.path or "/"
        method = request.method.upper()

        if path == "/health" and method == "GET":
            response = _json({"ok": True, "mode": "web"})
            await response(scope, receive, send)
            return

        if path == "/login" and method == "GET":
            from web_auth import login_page, user_from_request

            if user_from_request(request):
                await _redirect("/")(scope, receive, send)
                return
            await _html(login_page())(scope, receive, send)
            return

        if path == "/login" and method == "POST":
            await self._login(request, scope, receive, send)
            return

        if path == "/login/magic" and method == "GET":
            await self._magic(request, scope, receive, send)
            return

        if path == "/logout":
            from web_auth import clear_cookie_header

            response = _redirect("/login")
            response.headers["Set-Cookie"] = clear_cookie_header()
            await response(scope, receive, send)
            return

        from web_auth import user_from_request
        from web_context import bind_user

        user = user_from_request(request)
        if user is None and not _is_public(path):
            if path.startswith("/gradio") or "application/json" in (
                request.headers.get("accept") or ""
            ):
                await _json({"error": "auth"}, 401)(scope, receive, send)
                return
            await _redirect("/login")(scope, receive, send)
            return

        file_path = _extract_file_path(request)
        if file_path and not _file_allowed(file_path, user):
            await Response("No.", status_code=403)(scope, receive, send)
            return

        with bind_user(user):
            await self.app(scope, receive, send)

    async def _login(self, request, scope, receive, send):
        from web_auth import (
            AuthError,
            authenticate_license,
            cookie_header,
            issue_session,
            login_page,
            parse_login_form,
        )

        body = await request.body()
        try:
            email, key = parse_login_form(body, request.headers.get("content-type") or "")
            user = authenticate_license(email, key)
        except AuthError as exc:
            await _html(login_page(error=str(exc)), 401)(scope, receive, send)
            return
        except Exception:
            await _html(login_page(error="No pude validar la clave."), 401)(
                scope, receive, send
            )
            return
        token = issue_session(user)
        response = _redirect("/")
        response.headers["Set-Cookie"] = cookie_header(token)
        await response(scope, receive, send)

    async def _magic(self, request, scope, receive, send):
        from web_auth import (
            AuthError,
            cookie_header,
            issue_session,
            login_page,
            read_magic_token,
        )
        from web_context import WebUser, user_id_for_email

        token = request.query_params.get("token") or ""
        try:
            email = read_magic_token(token)
        except AuthError as exc:
            await _html(login_page(error=str(exc)), 401)(scope, receive, send)
            return
        user = WebUser(user_id=user_id_for_email(email), email=email)
        session = issue_session(user)
        response = _redirect("/")
        response.headers["Set-Cookie"] = cookie_header(session)
        await response(scope, receive, send)


def _extract_file_path(request) -> str | None:
    path = request.url.path or ""
    query = parse_qs(urlparse(str(request.url)).query)
    for key in ("file", "path"):
        values = query.get(key) or []
        if values:
            return values[0]
    for prefix in ("/file=", "/gradio_api/file=", "/gradio_api/file/"):
        if path.startswith(prefix) or prefix.rstrip("/") in path:
            if path.startswith("/file="):
                return path[len("/file=") :]
            if "/file=" in path:
                return path.split("/file=", 1)[1]
            if path.startswith("/gradio_api/file/"):
                return path[len("/gradio_api/file/") :]
    return None


def install_gate(app):
    if getattr(app, "_audio_separator_web_gate", False):
        return app
    app._audio_separator_web_gate = True
    app.add_middleware(WebGate)
    return app


def _ensure_models():
    from install_rvc_assets import first_install_ready, install_first_time_assets

    try:
        import shutil
        from app_env import models_dir, package_dir

        src = os.path.join(package_dir(), "mdx_models", "data.json")
        dest = os.path.join(models_dir(), "uvr", "data.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.isfile(src) and not os.path.isfile(dest):
            shutil.copy2(src, dest)
    except Exception:
        pass
    if first_install_ready():
        print("Modelos UVR/RVC listos.", flush=True)
        return
    print("Bajando modelos UVR/RVC (solo el primer arranque)…", flush=True)
    install_first_time_assets(log=lambda msg: print(msg, flush=True))


def _wrap_gradio_functions(demo):
    """Bind the session user inside Gradio worker threads."""
    import inspect

    import gradio as gr
    from web_auth import user_from_request
    from web_context import bind_user

    for block_fn in demo.fns.values():
        original = block_fn.fn
        if original is None or getattr(original, "_web_wrapped", False):
            continue

        def make(orig):
            is_gen = inspect.isgeneratorfunction(orig)

            def _user_from(request):
                if request is None:
                    return None
                user = user_from_request(request)
                if user is None:
                    raw = getattr(request, "request", None)
                    if raw is not None:
                        user = user_from_request(raw)
                return user

            if is_gen:

                def wrapped(*args, request: gr.Request = None, **kwargs):
                    user = _user_from(request)
                    with bind_user(user):
                        yield from orig(*args, **kwargs)

            else:

                def wrapped(*args, request: gr.Request = None, **kwargs):
                    user = _user_from(request)
                    with bind_user(user):
                        return orig(*args, **kwargs)

            wrapped.__name__ = getattr(orig, "__name__", "wrapped")
            wrapped._web_wrapped = True
            return wrapped

        block_fn.fn = make(original)


def launch_web(**overrides):
    from pwa_server import launch_with_pwa
    import app as audio_app
    import gradio.routes as routes

    demo = audio_app.build_server()
    _wrap_gradio_functions(demo)

    original = routes.App.create_app

    def create_app(blocks, *args, **kw):
        fastapi_app = original(blocks, *args, **kw)
        if blocks is demo:
            from pwa_server import install as install_pwa

            install_pwa(fastapi_app)
            install_gate(fastapi_app)
        return fastapi_app

    routes.App.create_app = create_app
    kwargs = audio_app.launch_kwargs(
        auth_dependency=None,
        server_name=os.environ.get("AUDIO_SEPARATOR_HOST") or "0.0.0.0",
        max_file_size="50mb",
        prevent_thread_lock=overrides.pop("prevent_thread_lock", False),
        quiet=overrides.pop("quiet", False),
    )
    kwargs.update(overrides)
    kwargs["auth_dependency"] = None
    try:
        return demo.launch(**kwargs)
    finally:
        routes.App.create_app = original


def main():
    from web_cleanup import start_sweeper
    from web_mode import session_secret

    session_secret()
    os.makedirs(os.environ.get("AUDIO_SEPARATOR_DATA") or "/data", exist_ok=True)
    os.makedirs(os.environ.get("AUDIO_SEPARATOR_MODELS") or "/models", exist_ok=True)
    try:
        _ensure_models()
    except Exception:
        traceback.print_exc()
        print("Sigo: Separar va a fallar hasta que estén los modelos.", flush=True)
    start_sweeper()
    launch_web()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
