# ============================================================
# Human Activity Recognition - Production Dockerfile
# Multi-stage build for optimized image size
# ============================================================

# ------------------------------------------------------------
# Stage 1: Builder - Install dependencies and build
# ------------------------------------------------------------
FROM python:3.10-slim as builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --user -r requirements.txt

# ------------------------------------------------------------
# Stage 2: Production - Minimal runtime image
# ------------------------------------------------------------
FROM python:3.10-slim as production

LABEL maintainer="HAR Team"
LABEL description="Human Activity Recognition Pipeline"
LABEL version="1.0.0"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH

COPY config/ ./config/
COPY src/ ./src/
COPY main.py .

RUN mkdir -p /app/data /app/results

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

ENTRYPOINT ["python", "main.py"]
CMD ["--data_dir", "/app/data", "--output_dir", "/app/results"]

# ------------------------------------------------------------
# Stage 3: Development - Full development environment
# ------------------------------------------------------------
FROM python:3.10-slim as development

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    git \
    curl \
    vim \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN pip install --no-cache-dir \
    jupyter \
    jupyterlab \
    ipykernel \
    notebook

RUN mkdir -p /app/data /app/results

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

CMD ["bash"]
