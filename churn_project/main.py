from src.preprocess import load_data
from src.train import train_model
from src.predict import predict

# Load data
df = load_data("data/Churn_Modelling.csv")

# Train model
model, scaler = train_model(df)

# Sample input
sample = [
    600, 1, 40, 3, 60000, 2, 1, 1, 50000, 1, 0
]

pred, score, risk = predict(sample)

print("\nResult:")
print("Prediction:", pred)
print("Churn Score:", score)
print("Risk:", risk)