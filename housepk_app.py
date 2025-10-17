print("\n==============================")
print("🚀 THIS IS THE CODE AFTER MODIFICATIONS From Armish")
print("==============================\n")

print("⚠️ CHANGE DETECTED: This file differs from the other version.\n")

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# --- Setup paths ---
APP_ROOT = os.path.dirname(__file__)
MODEL_DIR = os.path.join(APP_ROOT, "models")

# Load artifacts
print("[INFO] Loading model and preprocessing files...")
model = joblib.load(os.path.join(MODEL_DIR, "house_price_model.pkl"))
feature_list = joblib.load(os.path.join(MODEL_DIR, "model_features.pkl"))  # ordered
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
feature_field_map = joblib.load(os.path.join(MODEL_DIR, "feature_field_map.pkl"))
print("[INFO] Model and encoders loaded successfully!")
print(f"[DEBUG] Features used by model: {feature_list}\n")

# (rest of the code unchanged)
