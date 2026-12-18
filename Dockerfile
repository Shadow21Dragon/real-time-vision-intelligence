# CPU-only headless image. Webcam/GUI (--show) needs a desktop + display, so
# this image is for file input (video/image) in CI/containers.
FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 ffmpeg && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[yolo]"

# Model weights are downloaded on first run (mounted/cached via volume in compose).
RUN mkdir -p /data/outputs
ENTRYPOINT ["vision-intelligence", "run"]
CMD ["--help"]
