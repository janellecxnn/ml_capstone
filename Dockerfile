# API image: docker build -t fraud-api . && docker run -p 8000:8000 --env-file .env fraud-api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY api/ api/
COPY features/ features/
COPY ml/models/fraud_model_sparkov.pkl ml/models/thresholds-sparkov.json \
     ml/models/lgbm-v2.joblib ml/models/thresholds.json ml/models/

RUN useradd --create-home appuser
USER appuser

# Render / Cloud Run tell the app which port to use through $PORT
ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fs http://localhost:${PORT}/health || exit 1
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
