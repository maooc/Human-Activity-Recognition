# ============================================
# Stage 1: Builder Stage
# ============================================
FROM python:3.10-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --user -r requirements.txt

# ============================================
# Stage 2: Production Stage
# ============================================
FROM python:3.10-slim AS production

LABEL maintainer="Human Activity Recognition Team"
LABEL description="Human Activity Recognition ML Pipeline"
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

RUN mkdir -p /app/data /app/output

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

ENTRYPOINT ["python", "main.py"]
CMD ["--data_dir", "/app/data", "--output_dir", "/app/output"]
