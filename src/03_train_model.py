import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

import joblib

# -----------------------------
# 1. Load dataset
# -----------------------------
df = pd.read_csv("../data/eeg_band_dataset.csv")

print("Dataset loaded successfully")
print(df.head())

# -----------------------------
# 2. Split features & labels
# -----------------------------
X = df[["delta", "theta", "alpha", "beta"]]
y = df["label"]

# -----------------------------
# 3. Encode labels (text → numbers)
# -----------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nLabel mapping:")
for i, label in enumerate(label_encoder.classes_):
    print(f"{label} → {i}")

# -----------------------------
# 4. Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# -----------------------------
# 5. Train Random Forest model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel training completed")

# -----------------------------
# 6. Test model
# -----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# -----------------------------
# 7. Save model & encoder
# -----------------------------
joblib.dump(model, "../models/eeg_rf_model.pkl")
joblib.dump(label_encoder, "../models/label_encoder.pkl")

print("\nModel and label encoder saved successfully")
