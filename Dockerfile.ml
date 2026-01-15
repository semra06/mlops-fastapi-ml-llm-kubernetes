FROM python:3.12-slim

WORKDIR /app

COPY requirements-ml.txt .
RUN pip install --no-cache-dir -r requirements-ml.txt

# Proje dosyaları (GERÇEK yapıya göre)
COPY main_ml.py .
COPY database.py .
COPY models.py .
COPY routers ./routers
COPY saved_models_ml ./saved_models_ml

CMD ["uvicorn", "main_ml:app", "--host", "0.0.0.0", "--port", "8000"]
