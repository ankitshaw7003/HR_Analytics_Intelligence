FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1     HR_MODEL_PATH=/app/reports/modeling/best_model_pipeline.joblib     HR_DECISION_THRESHOLD=0.71

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --upgrade pip && python -m pip install -r requirements.txt

COPY src ./src
COPY dashboard.py .
COPY data ./data
COPY reports ./reports

ENV PYTHONPATH=/app/src

EXPOSE 8000 8501

CMD ["uvicorn", "hr_analytics.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
