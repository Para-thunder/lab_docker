# ===== Trainer Dockerfile =====
FROM python:3.10

# Set working directory
WORKDIR /trainer

# Copy trainer scripts
COPY train_model.py .
COPY wait-for-mlflow.sh .

# Make scripts executable
RUN chmod +x wait-for-mlflow.sh

# Install only necessary packages for training
RUN pip install --default-timeout=1000 scikit-learn pandas

# Default command
CMD ["./wait-for-mlflow.sh"]
