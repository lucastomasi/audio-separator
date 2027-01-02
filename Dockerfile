# Linux image for CI import checks of the RVC train/convert stack.
# The product itself is a local Mac desktop app, not a container service.
FROM python:3.12-slim
WORKDIR /app
COPY requirements-linux.txt requirements-vc.txt ./
RUN pip install --no-cache-dir --upgrade pip wheel \
    && pip install --no-cache-dir "setuptools==80.10.2" \
    && pip install --no-cache-dir -r requirements-linux.txt
COPY third_party/vc ./third_party/vc
COPY rvc_deps.py ./
ENV PYTHONPATH=/app/third_party/vc
CMD ["python", "-c", "import rvc_deps, json; mods=rvc_deps.scan_rvc_modules(); missing=rvc_deps.missing_modules(modules=mods); print(json.dumps({'modules': mods, 'missing': missing})); raise SystemExit(1 if missing else 0)"]
