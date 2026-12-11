# ResQ Sense API, CPU image.
#   docker build -t resq-sense .
#   docker run -p 8000:8000 -v resq-data:/data resq-sense
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch keeps the image small; dependencies change rarely, so cache this layer
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY resq_sense ./resq_sense
RUN pip install ".[api]"

# Bake the default weights into the image so it starts without network access
RUN python -c "from ultralytics import YOLO; YOLO('/app/yolov8n.pt')"

RUN useradd --create-home --uid 1000 resq && mkdir -p /data && chown -R resq /data /app
USER resq

ENV RESQ_MODEL_PATH=/app/yolov8n.pt \
    RESQ_DATA_DIR=/data \
    RESQ_SNAPSHOTS_DIR=/data/snapshots \
    RESQ_MODELS_DIR=/data/models \
    RESQ_LOG_JSON=true \
    YOLO_CONFIG_DIR=/tmp/ultralytics

VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["resq", "serve", "--host", "0.0.0.0", "--port", "8000"]
