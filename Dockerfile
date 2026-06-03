# ── Base image ────────────────────────────────────────────────────────────────
FROM python:3.9-slim

# ── System hygiene ─────────────────────────────────────────────────────────────
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── Working directory inside the container ────────────────────────────────────
WORKDIR /app

# ── Install Python dependencies (cached layer) ────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy source + data ────────────────────────────────────────────────────────
COPY run.py        .
COPY config.yaml   .
COPY data.csv      .

# ── Default command: run the pipeline with fixed paths inside the container ───
#    Outputs (metrics.json, run.log) are written to /app so they are visible
#    via `docker cp` or a volume mount if needed.
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
