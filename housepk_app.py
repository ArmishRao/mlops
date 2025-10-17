# app.py

print("\n==============================")
print("🚀 THIS IS THE CODE AFTER MODIFICATIONS 🚀")
print("==============================\n")

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

# --- Setup paths ---
APP_ROOT = os.path.dirname(__file__)
MODEL_DIR = os.path.join(APP_ROOT, "models")

# --- Load ML artifacts ---
print("[INFO] Loading model and preprocessing files...")
model = joblib.load(os.path.join(MODEL_DIR, "house_price_model.pkl"))
feature_list = joblib.load(os.path.join(MODEL_DIR, "model_features.pkl"))
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
feature_field_map = joblib.load(os.path.join(MODEL_DIR, "feature_field_map.pkl"))
print("[INFO] Model and encoders loaded successfully!")
print(f"[DEBUG] Features used by model: {feature_list}\n")

# --- Build feature metadata for form generation ---
feature_meta = []
for feat in feature_list:
    field_name = feature_field_map[feat]
    if feat in label_encoders:
        classes = [str(x) for x in label_encoders[feat].classes_.tolist()]
        feature_meta.append({
            "name": feat,
            "field": field_name,
            "type": "categorical",
            "options": classes
        })
    else:
        feature_meta.append({
            "name": feat,
            "field": field_name,
            "type": "numeric",
            "options": None
        })

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True


# --- Home Page ---
@app.route("/", methods=["GET"])
def index():
    print("[INFO] Rendering home page with input form...")
    return render_template("index.html", feature_meta=feature_meta)


# --- Handle Form Prediction ---
@app.route("/predict", methods=["POST"])
def predict():
    print("[INFO] Received prediction request via form.")
    row = []

    for feat in feature_list:
        field = feature_field_map[feat]
        val = request.form.get(field)
        print(f"[DEBUG] Feature '{feat}' → Raw value: {val}")

        if val is None:
            return f"Missing value for {feat}", 400

        if feat in label_encoders:
            le = label_encoders[feat]
            try:
                encoded = int(le.transform([val])[0])
                print(f"[DEBUG] Encoded categorical '{val}' → {encoded}")
            except Exception as e:
                print(f"[ERROR] Categorical encoding failed for {feat}: {val}")
                return f"Unexpected categorical value for {feat}: {val}", 400
            row.append(encoded)
        else:
            try:
                num_val = float(val)
                row.append(num_val)
            except:
                print(f"[ERROR] Invalid numeric value for {feat}: {val}")
                return f"Invalid numeric value for {feat}: {val}", 400

    X = np.array(row).reshape(1, -1)
    print(f"[DEBUG] Final input vector: {X}")

    pred = model.predict(X)[0]
    pred_fmt = round(float(pred), 2)
    print(f"[INFO] Predicted house price: {pred_fmt}")

    return render_template("result.html", prediction=pred_fmt)


# --- JSON API for programmatic use ---
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    if not data:
        return jsonify({"error": "JSON payload required"}), 400

    print("[INFO] Received JSON API prediction request.")
    row = []
    for feat in feature_list:
        if feat not in data:
            return jsonify({"error": f"Missing field: {feat}"}), 400

        val = data[feat]
        print(f"[DEBUG] {feat} → {val}")

        if feat in label_encoders:
            le = label_encoders[feat]
            try:
                encoded = int(le.transform([str(val)])[0])
            except Exception as e:
                return jsonify({"error": f"Invalid categorical value for {feat}: {val}"}), 400
            row.append(encoded)
        else:
            try:
                row.append(float(val))
            except:
                return jsonify({"error": f"Invalid numeric value for {feat}: {val}"}), 400

    X = np.array(row).reshape(1, -1)
    pred = model.predict(X)[0]
    print(f"[INFO] API prediction result: {pred}")
    return jsonify({"prediction": float(pred)})


# --- Run server ---
if __name__ == "__main__":
    print("[START] Flask app running at http://127.0.0.1:5000/")
    app.run(debug=True, port=5000)
