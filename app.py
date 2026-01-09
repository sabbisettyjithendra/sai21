from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import random
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load model
model = joblib.load("model.pkl")

# Example encoders
gender_map = {"Male": 0, "Female": 1, "Other": 2}
level_map = {"Low": 0, "Medium": 1, "High": 2}

# -----------------------------------
# 1️⃣ Health Check API
# -----------------------------------
@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "OK",
        "message": "Flask server is running 🚀"
    })

# -----------------------------------
# 2️⃣ Mock Predict API (NO MODEL)
# -----------------------------------
@app.route("/mock-predict", methods=["POST"])
def mock_predict():
    data = request.json

    return jsonify({
        "success": True,
        "received_data": data,
        "mock_prediction": round(random.uniform(0, 10), 2)
    })

# -----------------------------------
# 3️⃣ Echo API (DEBUG PURPOSE)
# -----------------------------------
@app.route("/echo", methods=["POST"])
def echo():
    return jsonify({
        "you_sent": request.json
    })

# -----------------------------------
# REAL MODEL API
# -----------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    try:
        input_df = pd.DataFrame([{
            "age": data["age"],
            "gender": data["gender"],
            "occupation": data["occupation"],
            "stress_level": data["stress_level"],
            "anxiety_level": data["anxiety_level"],
            "sleep_hours": data["sleep_hours"],
            "mood_score": data["mood_score"],
            "concentration_level": data["concentration_level"],
            "energy_level": data["energy_level"],
            "screen_time_hours": data["screen_time_hours"],
            "social_withdrawal": data["social_withdrawal"],
            "physical_activity_minutes": data["physical_activity_minutes"]
        }])

        # 🔹 Model prediction
        prediction = model.predict(input_df)[0]

        # 🔹 Prediction confidence
        proba = model.predict_proba(input_df).max()

        # 🔴 FORCE HIGH STRESS WHEN CONFIDENCE IS VERY HIGH
        if proba > 0.80 and prediction != "Normal":
            prediction = "High Stress"

        # 🔹 Mental health status mapping
        if prediction == "Normal":
            status = "Healthy"
            message = "You seem to be doing well. Maintain your healthy routine 🌱"
        elif prediction == "Mild Stress":
            status = "Watchful"
            message = "Early signs of stress detected. Try improving sleep and relaxation 🧘"
        elif prediction in ["High Stress", "Depression Risk"]:
            status = "At Risk"
            message = "High stress detected. Consider lifestyle changes or professional support ⚠️"
        else:
            status = "Unknown"
            message = "Unable to determine mental health status."

        return jsonify({
            "success": True,
            "prediction": prediction,
            "confidence": round(float(proba), 2),
            "mental_health_status": status,
            "message": message
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        })

if __name__ == "__main__":
    app.run(debug=True)
