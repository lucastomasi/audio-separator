# Online Audio Separator — Linux x86_64 CPU. Models are NOT baked in.
# Ubuntu base: this Cloud VM can reach archive.ubuntu.com (deb.debian.org is blocked here).
FROM ubuntu:24.04

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive \
    AUDIO_SEPARATOR_MODE=web \
    AUDIO_SEPARATOR_DATA=/data \
    AUDIO_SEPARATOR_MODELS=/models \
    AUDIO_SEPARATOR_HOST=0.0.0.0 \
    AUDIO_SEPARATOR_PORT=7860 \
    AUDIO_SEPARATOR_VC_PYTHON=/opt/venv-vc/bin/python

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        python3-pip \
        ffmpeg \
        libsndfile1 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sfn /usr/bin/python3.12 /usr/bin/python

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

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

ENTRYPOINT ["/app/docker/entrypoint.sh"]
