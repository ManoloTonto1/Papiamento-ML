# Papiamento translator (CPU by default). Build context = repo root; see compose.yaml.
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX}
COPY serve/requirements.txt /app/serve/requirements.txt
RUN pip install --no-cache-dir -r /app/serve/requirements.txt

# Aruban spelling rules (public, CC BY 4.0), used by the Curaçao -> Aruba spelling converter
RUN git clone --depth 1 https://github.com/ARUBAGOV33/papiamento /app/data/raw/arubagov33

WORKDIR /app
COPY nmt/pipeline.py nmt/education.py /app/nmt/
COPY data/rulings/native_rulings.tsv /app/data/rulings/native_rulings.tsv
COPY serve/*.py /app/serve/
COPY serve/static /app/serve/static

ENV HF_HOME=/hf-cache PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=error HF_HUB_DISABLE_PROGRESS_BARS=1
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fs localhost:8000/health || exit 1
CMD ["uvicorn", "serve.server:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "/app"]
