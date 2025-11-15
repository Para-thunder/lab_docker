import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("http://mlflow:5000")
mlflow.set_experiment("StudentPass")

# Dummy dataset
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train, y_train)
acc = model.score(X_test, y_test)

with mlflow.start_run() as run:
    mlflow.sklearn.log_model(model, "model")
    mlflow.log_metric("accuracy", acc)
    print(f"Model logged → Accuracy: {acc}")

    # Optional: Register model in Model Registry
    from mlflow.tracking import MlflowClient
    client = MlflowClient(tracking_uri="http://mlflow:5000")
    try:
        client.create_registered_model("StudentPassModel")
    except Exception as e:
        # Model might already exist
        pass
    client.create_model_version(
        name="StudentPassModel",
        source=f"runs:/{run.info.run_id}/model",
        run_id=run.info.run_id
    )
