# Dashboard image (used by docker-compose). Build from the repo root:
#   docker build -f frontend/Dockerfile -t fraud-ui .
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY frontend/requirements.txt frontend/requirements.txt
RUN pip install -r frontend/requirements.txt

COPY .streamlit/ .streamlit/
COPY frontend/ frontend/
COPY simulator/sample_batch.csv simulator/sample_batch.csv

RUN useradd --create-home appuser
USER appuser
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
