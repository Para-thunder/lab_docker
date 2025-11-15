FROM python:3.10

WORKDIR /app

RUN pip install --default-timeout=1000 flask pymongo mlflow scikit-learn pandas

COPY app.py .

CMD ["python", "app.py"]
