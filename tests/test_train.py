import os
import json
import joblib
import pytest
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from src.train import load_config, train_model

CONFIG_PATH = "config/config.json"

def test_config_exists():
    assert os.path.exists(CONFIG_PATH), "Config file missing!"

def test_config_content():
    config = load_config(CONFIG_PATH)
    assert "C" in config and isinstance(config["C"], float)
    assert "solver" in config and isinstance(config["solver"], str)
    assert "max_iter" in config and isinstance(config["max_iter"], int)

def test_model_training():
    train_model()
    assert os.path.exists("models/model_train.pkl"), "Model file not created!"
    model = joblib.load("models/model_train.pkl")
    assert isinstance(model, LogisticRegression), "Model is not LogisticRegression!"

def test_model_accuracy():
    digits = load_digits()
    X, y = digits.data, digits.target
    model = joblib.load("models/model_train.pkl")
    acc = model.score(X, y)
    assert acc > 0.8, f"Accuracy too low: {acc}"
