import os
import pandas as pd
import numpy as np
import joblib
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
warnings.filterwarnings("ignore")

# --- Placeholder: Train and save a model if not exists ---
_MODEL_PATH = "water_quality_model.pkl"

_bundle = None # Initialize _bundle to None

if not os.path.exists(_MODEL_PATH):
    print(f"Model file '{_MODEL_PATH}' not found. Training a placeholder model...")
    # Load the dataset
    df = pd.read_csv('/content/water_potability.csv')

    # Handle missing values (simple imputation for demonstration)
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mean())

    # Define features (X) and target (y)
    # Using all numerical columns except 'Potability' as features for simplicity
    X = df.drop('Potability', axis=1)
    y = df['Potability']

    # Train a simple Logistic Regression model
    model = LogisticRegression(random_state=42, solver='liblinear')
    model.fit(X, y)

    # Create a simple bundle (model and feature names)
    _bundle = {
        'model': model,
        'feature_names': X.columns.tolist()
    }

    # Save the model
    joblib.dump(_bundle, _MODEL_PATH)
    print(f"Placeholder model saved to '{_MODEL_PATH}'.")
else:
    print(f"Model file '{_MODEL_PATH}' found. Loading existing model...")
    _bundle = joblib.load(_MODEL_PATH) # Load existing model


def predict_safety(sensor_readings: dict) -> dict:
    """
    Takes your 3 real sensor readings and returns a safety verdict.

    Parameters
    ----------
    sensor_readings : dict
        Must contain: ph, turbidity, and either tds or solids.
        Optionally contains: temperature (used for biological risk warning only,
        not fed into the ML model ─ it is not in the training dataset).

    Returns
    -------
    dict with keys:
        safe        : bool
        label       : str  ─ "SAFE TO DRINK" or "NOT SAFE TO DRINK"
        confidence  : float  ─ percentage, e.g. 84.3
        safe_prob   : float  ─ probability water is safe, e.g. 84.3
        unsafe_prob : float  ─ probability water is unsafe, e.g. 15.7
        reasons     : list of str ─ which parameters failed and why

    Example
    -------
        result = predict_safety({"ph": 7.1, "turbidity": 2.3, "tds": 310})
        print(result["label"])       # SAFE TO DRINK
        print(result["confidence"])  # 84.3
    """

    b = _bundle