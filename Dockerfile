FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

# Install OpenMP runtime required by CatBoost prebuilt Linux wheels
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

COPY requirements-serving.txt ./
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY serving/ ./serving/
COPY src/ ./src/
COPY docs/taxonomy_dictionary.json ./docs/taxonomy_dictionary.json
COPY --chown=appuser:appuser models/pricing/latest/ ./models/pricing/latest/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# shortcut: single Uvicorn worker because Gradio holds UI session/queue state in-process; scale horizontally via container replicas
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
