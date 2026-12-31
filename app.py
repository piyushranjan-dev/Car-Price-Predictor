from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS, cross_origin

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "LinearRegressionModel.pkl"
DATA_PATH = BASE_DIR / "Cleaned_Car_data.csv"

MIN_YEAR = 1990
MAX_YEAR = 2026
MIN_KMS = 0
MAX_KMS = 1_000_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("car_price_predictor")

app = Flask(__name__)
CORS(app)


def load_artifacts() -> tuple[Any, pd.DataFrame]:
    """Load the serialized regression pipeline and cleaned car dataset."""
    with MODEL_PATH.open("rb") as model_file:
        loaded_model = pickle.load(model_file)

    df = pd.read_csv(DATA_PATH)
    unnamed_cols = [col for col in df.columns if col.startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    return loaded_model, df


model, car = load_artifacts()

COMPANIES: list[str] = sorted(car["company"].dropna().unique().tolist())
COMPANY_MODELS: dict[str, list[str]] = {
    company: sorted(group["name"].dropna().unique().tolist())
    for company, group in car.groupby("company")
}
ALL_MODELS: set[str] = set(car["name"].dropna().unique().tolist())
YEARS: list[int] = sorted((int(y) for y in car["year"].dropna().unique()), reverse=True)
FUEL_TYPES: list[str] = sorted(car["fuel_type"].dropna().unique().tolist())
MODEL_FUEL_TYPES: dict[str, list[str]] = {
    name: sorted(group["fuel_type"].dropna().unique().tolist())
    for name, group in car.groupby("name")
}
DATASET_STATS: dict[str, int] = {
    "total_records": int(len(car)),
    "company_count": len(COMPANIES),
    "model_count": len(ALL_MODELS),
    "min_year": int(car["year"].min()),
    "max_year": int(car["year"].max()),
}


def format_inr(amount: float) -> str:
    """Format a rupee amount using the Indian numbering system."""
    rounded = int(round(amount))
    sign = "-" if rounded < 0 else ""
    digits = str(abs(rounded))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"

    last_three = digits[-3:]
    leading = digits[:-3]
    groups = []
    while len(leading) > 2:
        groups.append(leading[-2:])
        leading = leading[:-2]
    if leading:
        groups.append(leading)
    formatted_leading = ",".join(reversed(groups))
    return f"{sign}₹{formatted_leading},{last_three}"


def parse_prediction_input(payload: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and normalize prediction inputs from form or JSON payloads."""
    company = str(payload.get("company", "")).strip()
    car_model = str(payload.get("car_models") or payload.get("car_model") or "").strip()
    fuel_type = str(payload.get("fuel_type", "")).strip()
    raw_year = payload.get("year")
    raw_kms = payload.get("kilo_driven") if payload.get("kilo_driven") is not None else payload.get("kms_driven")

    if not company or company == "Select Company":
        return None, "Please select a car company."
    if company not in COMPANY_MODELS:
        return None, f"Unsupported company: '{company}'."

    if not car_model:
        return None, "Please select a car model."
    if car_model not in COMPANY_MODELS[company]:
        return None, f"Model '{car_model}' does not match company '{company}'."

    if not fuel_type:
        return None, "Please select a fuel type."
    if fuel_type not in FUEL_TYPES:
        return None, f"Unsupported fuel type: '{fuel_type}'."

    try:
        year = int(str(raw_year).strip())
    except (TypeError, ValueError):
        return None, "Please select a valid purchase year."
    if not (MIN_YEAR <= year <= MAX_YEAR):
        return None, f"Purchase year must be between {MIN_YEAR} and {MAX_YEAR}."

    if raw_kms is None or str(raw_kms).strip() == "":
        return None, "Please enter the kilometres driven."
    try:
        kms_cleaned = str(raw_kms).replace(",", "").strip()
        kms_driven = int(float(kms_cleaned))
    except (TypeError, ValueError):
        return None, "Kilometres driven must be a valid number."
    if not (MIN_KMS <= kms_driven <= MAX_KMS):
        return None, f"Kilometres driven must be between {MIN_KMS:,} and {MAX_KMS:,} km."

    return {
        "company": company,
        "car_model": car_model,
        "year": year,
        "fuel_type": fuel_type,
        "kms_driven": kms_driven,
    }, None


def find_comparable_cars(
    company: str,
    car_model: str,
    year: int,
    kms_driven: int,
    fuel_type: str,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Return closest matching historical listings from the cleaned dataset."""
    exact_model = car[car["name"] == car_model].copy()
    pool = exact_model if not exact_model.empty else car[car["company"] == company].copy()
    if pool.empty:
        return []

    pool["fuel_penalty"] = (pool["fuel_type"] != fuel_type).astype(int)
    pool["year_diff"] = (pool["year"] - year).abs()
    pool["kms_diff"] = (pool["kms_driven"] - kms_driven).abs()

    closest = (
        pool.sort_values(by=["fuel_penalty", "year_diff", "kms_diff", "Price"])
        .drop_duplicates(subset=["name", "year", "kms_driven", "fuel_type", "Price"])
        .head(limit)
    )

    return [
        {
            "name": str(row["name"]),
            "company": str(row["company"]),
            "year": int(row["year"]),
            "kms_driven": int(row["kms_driven"]),
            "fuel_type": str(row["fuel_type"]),
            "price": int(row["Price"]),
            "formatted_price": format_inr(float(row["Price"])),
        }
        for _, row in closest.iterrows()
    ]


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        companies=COMPANIES,
        company_models=COMPANY_MODELS,
        years=YEARS,
        fuel_types=FUEL_TYPES,
        model_fuel_types=MODEL_FUEL_TYPES,
        stats=DATASET_STATS,
    )


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", **DATASET_STATS})


@app.route("/api/models", methods=["GET"])
def get_models():
    company = request.args.get("company", "").strip()
    if company:
        if company not in COMPANY_MODELS:
            return jsonify({"error": f"Unknown company: '{company}'"}), 404
        return jsonify({"company": company, "models": COMPANY_MODELS[company]})
    return jsonify({"company_models": COMPANY_MODELS})


@app.route("/predict", methods=["POST"])
@cross_origin()
def predict():
    payload: Mapping[str, Any]
    if request.is_json:
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.form

    cleaned, error_message = parse_prediction_input(payload)
    if error_message or cleaned is None:
        return jsonify({"error": error_message or "Invalid input."}), 400

    features = pd.DataFrame(
        {
            "name": [cleaned["car_model"]],
            "company": [cleaned["company"]],
            "year": [cleaned["year"]],
            "kms_driven": [cleaned["kms_driven"]],
            "fuel_type": [cleaned["fuel_type"]],
        }
    )

    try:
        raw_value = float(np.round(model.predict(features)[0], 2))
    except Exception:
        logger.exception("Prediction failed for payload: %s", cleaned)
        return jsonify({"error": "Failed to compute price prediction."}), 500

    clamped = raw_value < 0
    final_value = 0.0 if clamped else raw_value
    comparables = find_comparable_cars(
        company=cleaned["company"],
        car_model=cleaned["car_model"],
        year=cleaned["year"],
        kms_driven=cleaned["kms_driven"],
        fuel_type=cleaned["fuel_type"],
    )

    logger.info("Predicted %s for %s", format_inr(final_value), cleaned)
    return jsonify(
        {
            "prediction": final_value,
            "raw_prediction": raw_value,
            "formatted_price": format_inr(final_value),
            "clamped": clamped,
            "input": cleaned,
            "comparables": comparables,
        }
    )


@app.errorhandler(404)
def not_found(_err):
    if request.path.startswith("/api/") or request.path == "/predict":
        return jsonify({"error": "Endpoint not found."}), 404
    return "Page not found", 404


@app.errorhandler(500)
def internal_error(_err):
    if request.path.startswith("/api/") or request.path == "/predict":
        return jsonify({"error": "Internal server error."}), 500
    return "Internal server error", 500


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5001"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
