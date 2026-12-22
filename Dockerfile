FROM python:3.12-slim

# OpenCV (used by Ultralytics) needs these shared libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# CPU-only torch: the GPU build is ~2 GB larger and a single photo runs fine on CPU.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[ml]"

RUN useradd --create-home app
USER app
# Mount trained weights at runtime: docker run -v ./weights:/app/weights ...
ENV DAMAGE_WEIGHTS=/app/weights/best.pt
EXPOSE 8000
CMD ["uvicorn", "damage_detect.api:app", "--host", "0.0.0.0", "--port", "8000"]
