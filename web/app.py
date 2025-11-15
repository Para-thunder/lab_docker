from flask import Flask, request, jsonify
import mlflow
import mlflow.sklearn
import time

app = Flask(__name__)

mlflow.set_tracking_uri("http://mlflow:5000")
model_name = "StudentPassModel"

# Function to safely load the latest model
def load_model():
    while True:
        try:
            model = mlflow.sklearn.load_model(f"models:/{model_name}/latest")
            print("Model loaded successfully!")
            return model
        except Exception as e:
            print("Model not ready yet, retrying in 2 seconds...")
            time.sleep(2)

model = load_model()

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = data["features"]
    prediction = model.predict([features])
    return jsonify({"prediction": prediction.tolist()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
