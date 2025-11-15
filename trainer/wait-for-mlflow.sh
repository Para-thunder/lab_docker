#!/bin/bash
# wait-for-mlflow.sh

MLFLOW_HOST=${MLFLOW_HOST:-mlflow}
MLFLOW_PORT=${MLFLOW_PORT:-5000}

echo "Waiting for MLflow at $MLFLOW_HOST:$MLFLOW_PORT ..."

while ! python - <<END
import socket
s = socket.socket()
try:
    s.connect(("$MLFLOW_HOST", int("$MLFLOW_PORT")))
    exit(0)
except:
    exit(1)
END
do
    echo "MLflow not ready, sleeping 3s..."
    sleep 3
done

echo "MLflow is up! Starting trainer..."
python train_model.py
