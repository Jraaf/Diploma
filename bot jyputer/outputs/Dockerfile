# ── Fall-detector service ─────────────────────────────────────────────────
# Runs fall_detector.py with CPU-only PyTorch.
# For GPU support replace the torch/torchvision install line with the CUDA
# variant: https://pytorch.org/get-started/locally/

FROM python:3.11-slim

# OpenCV runtime dependencies (headless build needs these shared libs)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgl1-mesa-glx \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (layer cached unless requirements change)
RUN pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir \
        opencv-python-headless \
        numpy \
        requests \
        pyserial

# Copy application code
COPY fall_detector.py .

# Model file is expected at /app/outputs/fall_detector_optimized.pt
# Mount it as a volume (see docker-compose.yml) so you don't have to
# rebuild the image when the model changes.
RUN mkdir -p outputs

# Always run headless inside the container (no display server)
ENV HEADLESS=true

CMD ["python", "fall_detector.py"]
