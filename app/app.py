from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load AI model
model = joblib.load("../models/eeg_rf_model.pkl")
encoder = joblib.load("../models/label_encoder.pkl")

@app.route("/")
def home():
    return "EEG AI Website Running"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.json

    delta = data["delta"]
    theta = data["theta"]
    alpha = data["alpha"]
    beta  = data["beta"]

    eeg_sample = [[delta, theta, alpha, beta]]

    prediction = model.predict(eeg_sample)
    state = encoder.inverse_transform(prediction)[0]

    if state == "Focused":
        command = "START"
    elif state == "Relaxed":
        command = "STOP"
    elif state == "Fatigued":
        command = "SLOW"
    else:
        command = "EMERGENCY"

    return jsonify({
        "mental_state": state,
        "command": command
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)