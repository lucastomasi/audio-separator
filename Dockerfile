# Online Audio Separator — Linux x86_64 CPU. Models are NOT baked in.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AUDIO_SEPARATOR_MODE=web \
    AUDIO_SEPARATOR_DATA=/data \
    AUDIO_SEPARATOR_MODELS=/models \
    AUDIO_SEPARATOR_HOST=0.0.0.0 \
    AUDIO_SEPARATOR_PORT=7860 \
    AUDIO_SEPARATOR_VC_PYTHON=/opt/venv-vc/bin/python

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU wheels: prefer the PyTorch CPU index; fall back to PyPI if that host is blocked.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip wheel setuptools \
    && ( /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
            torch==2.2.2 torchaudio==2.2.2 \
         || /opt/venv/bin/pip install torch==2.2.2 torchaudio==2.2.2 ) \
    && python -m venv /opt/venv-vc \
    && /opt/venv-vc/bin/pip install --upgrade pip wheel setuptools \
    && ( /opt/venv-vc/bin/pip install --index-url https://download.pytorch.org/whl/cpu \
            torch==2.2.2 torchaudio==2.2.2 \
         || /opt/venv-vc/bin/pip install torch==2.2.2 torchaudio==2.2.2 )

COPY requirements-linux.txt requirements-linux-vc.txt /app/
RUN /opt/venv/bin/pip install -r /app/requirements-linux.txt \
    && /opt/venv-vc/bin/pip install -r /app/requirements-linux-vc.txt

COPY . /app
RUN chmod +x /app/docker/entrypoint.sh \
    && mkdir -p /data /models \
    && ln -sfn /opt/venv /app/.venv \
    && ln -sfn /opt/venv-vc /app/.venv-vc

ENV PATH="/opt/venv/bin:$PATH"

EXPOSE 7860
VOLUME ["/data", "/models"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
