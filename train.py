from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Cleaned_Car_data.csv"
MODEL_PATH = BASE_DIR / "LinearRegressionModel.pkl"
MAX_PRICE_OUTLIER = 6_000_000
RANDOM_STATE = 302


def train_and_save() -> None:
    """Train the car price regression pipeline and persist it to disk."""
    df = pd.read_csv(DATA_PATH)
    unnamed_cols = [col for col in df.columns if col.startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)

    df = df[df["Price"] < MAX_PRICE_OUTLIER].reset_index(drop=True)

    features = df[["name", "company", "year", "kms_driven", "fuel_type"]]
    target = df["Price"]

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.1, random_state=RANDOM_STATE
    )

    preprocessor = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["name", "company", "fuel_type"]),
        remainder="passthrough",
    )
    pipeline = make_pipeline(preprocessor, LinearRegression())
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)

    with MODEL_PATH.open("wb") as model_file:
        pickle.dump(pipeline, model_file)

    print(f"Saved model to {MODEL_PATH.name} | R2: {r2:.4f} | Test MAE: ₹{mae:,.0f}")


if __name__ == "__main__":
    train_and_save()
