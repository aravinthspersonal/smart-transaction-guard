
import pandas as pd
import joblib

# Load trained Random Forest model and scaler
model = joblib.load("models/final_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Expected input features (30 columns)
FEATURES = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


def predict_transaction(transaction):

    # Arrange transaction features in the correct order
    df = pd.DataFrame(
        [[transaction[feature] for feature in FEATURES]],
        columns=FEATURES
    )

    # Scale Time and Amount
    df[["Time", "Amount"]] = scaler.transform(
        df[["Time", "Amount"]]
    )

    # Get fraud probability
    fraud_probability = model.predict_proba(df)[0][1]

    # Classification threshold
    threshold = 0.4

    # Classify transaction
    if fraud_probability >= threshold:
        prediction = "Fraud"
        risk_level = "HIGH"
    else:
        prediction = "Legitimate"
        risk_level = "LOW"

    # Return prediction result
    return {
        "prediction": prediction,
        "fraud_probability": round(float(fraud_probability), 4),
        "threshold": threshold,
        "risk_level": risk_level
    }
