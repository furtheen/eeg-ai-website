from flask import Flask, request, jsonify
import joblib
import numpy as np
import os

# Create Flask app
app = Flask(__name__)

# -------------------------------
# Load AI Model (Render-safe path)
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "..", "models", "eeg_rf_model.pkl")
encoder_path = os.path.join(BASE_DIR, "..", "models", "label_encoder.pkl")

model = joblib.load(model_path)
encoder = joblib.load(encoder_path)


# -------------------------------
# Home Route
# -------------------------------
@app.route("/")
def home():
    return "EEG AI Website Running ✅"


# -------------------------------
# Prediction Route
# -------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    # Receive EEG band values
    delta = data["delta"]
    theta = data["theta"]
    alpha = data["alpha"]
    beta = data["beta"]

    # Prepare input for model
    eeg_sample = [[delta, theta, alpha, beta]]

    # Predict mental state
    prediction = model.predict(eeg_sample)
    state = encoder.inverse_transform(prediction)[0]

    # Decide machine command
    if state == "Focused":
        command = "START"
    elif state == "Relaxed":
        command = "STOP"
    elif state == "Fatigued":
        command = "SLOW"
    else:
        command = "EMERGENCY"

    # Send response
    return jsonify({
        "mental_state": state,
        "command": command
    })


# -------------------------------
# Local Run (for testing only)
# -------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)