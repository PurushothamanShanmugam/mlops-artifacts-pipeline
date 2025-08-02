import json
import joblib
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import os

def load_config(path="config/config.json"):
    with open(path, "r") as f:
        return json.load(f)

def train_model():
    # Load dataset
    digits = load_digits()
    X = digits.data
    y = digits.target
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Load config
    config = load_config()
    
    # Train model
    model = LogisticRegression(
        C=config["C"],
        solver=config["solver"],
        max_iter=config["max_iter"]
    )
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    
    # Save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model_train.pkl")
    print("Model saved at models/model_train.pkl")

if __name__ == "__main__":
    train_model()
