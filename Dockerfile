# BIST-Trend-Forecaster — Production Container (Multi-Arch Slim Python 3.11)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# XGBoost / LightGBM OpenMP çalışma zamanı (libgomp1) ve sağlık kontrolü (curl)
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 curl && \
    rm -rf /var/lib/apt/lists/*

# Güvenlik: Root olmayan uygulama kullanıcısı
RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

ARG INSTALL_API=false

COPY requirements.txt requirements-api.txt ./
RUN pip install --upgrade pip && \
    if [ "$INSTALL_API" = "true" ]; then pip install -r requirements-api.txt; else pip install -r requirements.txt; fi

COPY --chown=appuser:appuser app.py ./
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser models/ ./models/
COPY --chown=appuser:appuser data/ ./data/
COPY --chown=appuser:appuser assets/ ./assets/
COPY --chown=appuser:appuser .streamlit/ ./.streamlit/

USER appuser
EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
