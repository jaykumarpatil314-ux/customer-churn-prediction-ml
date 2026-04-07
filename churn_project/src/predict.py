import joblib
import pandas as pd

def predict(sample):
    # Load model & scaler
    model = joblib.load("models/model.pkl")
    scaler = joblib.load("models/scaler.pkl")

    # Define column names (VERY IMPORTANT)
    columns = [
        'CreditScore', 'Gender', 'Age', 'Tenure', 'Balance',
        'NumOfProducts', 'HasCrCard', 'IsActiveMember',
        'EstimatedSalary', 'Geography_Germany', 'Geography_Spain'
    ]

    # Convert sample into DataFrame
    sample_df = pd.DataFrame([sample], columns=columns)

    # Scale input
    sample_scaled = scaler.transform(sample_df)

    # Prediction
    pred = model.predict(sample_scaled)[0]
    prob = model.predict_proba(sample_scaled)[0][1]

    # Churn score
    score = int(prob * 100)

    # Risk category
    if score < 30:
        risk = "Low"
    elif score < 70:
        risk = "Medium"
    else:
        risk = "High"

    return pred, score, risk