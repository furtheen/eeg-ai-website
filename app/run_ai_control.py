import numpy as np
import joblib

# -----------------------------
# 1. Load trained model & encoder
# -----------------------------
model = joblib.load("../models/eeg_rf_model.pkl")
label_encoder = joblib.load("../models/label_encoder.pkl")

print("Model and encoder loaded successfully")

# -----------------------------
# 2. Simulated live EEG input
# Format: [delta, theta, alpha, beta]
# -----------------------------

# Example 1: Relaxed state (high alpha)
eeg_sample = np.array([[2.0, 3.0, 10.5, 3.0]])

# You can change values and test
# eeg_sample = np.array([[1.5, 2.5, 4.0, 12.0]])  # Focused
# eeg_sample = np.array([[4.5, 6.0, 3.0, 2.0]])   # Fatigued
# eeg_sample = np.array([[2.0, 4.0, 3.0, 15.0]])  # Stressed

# -----------------------------
# 3. Predict mental state
# -----------------------------
prediction = model.predict(eeg_sample)
predicted_label = label_encoder.inverse_transform(prediction)

print("\nPredicted Mental State:", predicted_label[0])

# -----------------------------
# 4. Decision logic (Automation)
# -----------------------------
if predicted_label[0] == "Focused":
    command = "START MACHINE"
elif predicted_label[0] == "Relaxed":
    command = "STOP MACHINE"
elif predicted_label[0] == "Fatigued":
    command = "REDUCE SPEED"
else:
    command = "EMERGENCY STOP"

print("Control Command:", command)
