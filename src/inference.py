import joblib
from sklearn.datasets import load_digits
import os

MODEL_PATH = "models/model_train.pkl"

def run_inference():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained model not found. Please run training first.")
    
    model = joblib.load(MODEL_PATH)
    digits = load_digits()
    X, y = digits.data, digits.target
    preds = model.predict(X[:10])  # Predict first 10 samples
    print("Predictions on first 10 samples:", preds.tolist())

if __name__ == "__main__":
    run_inference()
