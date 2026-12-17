"""
House Price Predictor
=====================
A Flask web application that serves a scikit-learn Linear Regression model
for real-estate price estimation.

Endpoints
---------
GET  /                  Web UI
POST /api/predict       JSON prediction API
GET  /api/model-info    Model metadata and per-feature impact
GET  /health            Health check (used by Render)

Author : Asmita Balaji Nagre
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any

import pandas as pd
from flask import Flask, jsonify, render_template, request
import pickle

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "linear.pkl"))

AUTHOR = {
    "name": "Asmita Balaji Nagre",
    "role": "AI & Data Science Student",
    "github": os.getenv("GITHUB_URL", ""),      # e.g. https://github.com/<username>
    "linkedin": os.getenv("LINKEDIN_URL", ""),  # e.g. https://linkedin.com/in/<username>
}

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("house-price-app")


# --------------------------------------------------------------------------- #
# Feature schema (single source of truth for the form, validation and API)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeatureSpec:
    name: str          # column name the model was trained on
    label: str         # label shown in the UI
    unit: str          # short unit shown next to the label
    min: float
    max: float
    step: float
    placeholder: str
    kind: str = "number"   # "number" or "range"
    integer: bool = False


FEATURES: list[FeatureSpec] = [
    FeatureSpec("Square_Footage", "Square Footage", "sq ft", 300, 10000, 1, "e.g. 2000", integer=True),
    FeatureSpec("Num_Bedrooms", "Bedrooms", "", 1, 10, 1, "e.g. 3", integer=True),
    FeatureSpec("Num_Bathrooms", "Bathrooms", "", 1, 10, 1, "e.g. 2", integer=True),
    FeatureSpec("Year_Built", "Year Built", "", 1800, datetime.now().year, 1, "e.g. 2005", integer=True),
    FeatureSpec("Lot_Size", "Lot Size", "acres", 0, 50, 0.01, "e.g. 1.5"),
    FeatureSpec("Garage_Size", "Garage Size", "cars", 0, 6, 1, "e.g. 2", integer=True),
    FeatureSpec("Neighborhood_Quality", "Neighborhood Quality", "1–10", 1, 10, 1, "5", kind="range", integer=True),
]
FEATURE_NAMES = [f.name for f in FEATURES]


# --------------------------------------------------------------------------- #
# Model loading (once, at start-up)
# --------------------------------------------------------------------------- #
def load_model(path: str):
    """Load the pickled model and verify it matches the expected schema."""
    with open(path, "rb") as fh:
        loaded = pickle.load(fh)  # trusted, self-trained artefact

    trained_on = list(getattr(loaded, "feature_names_in_", FEATURE_NAMES))
    if trained_on != FEATURE_NAMES:
        raise RuntimeError(f"Feature mismatch. Model expects {trained_on}, app uses {FEATURE_NAMES}")
    logger.info("Model loaded: %s (%d features)", type(loaded).__name__, len(trained_on))
    return loaded


model = load_model(MODEL_PATH)

# Per-feature impact derived directly from the model coefficients
FEATURE_IMPACT = [
    {"feature": spec.label, "unit": spec.unit, "effect": float(coef)}
    for spec, coef in zip(FEATURES, model.coef_)
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def validate(payload: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    """Validate raw input. Returns (clean_values, errors)."""
    clean: dict[str, float] = {}
    errors: dict[str, str] = {}

    for spec in FEATURES:
        raw = payload.get(spec.name)
        if raw in (None, ""):
            errors[spec.name] = f"{spec.label} is required."
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors[spec.name] = f"{spec.label} must be a number."
            continue
        if not spec.min <= value <= spec.max:
            errors[spec.name] = f"{spec.label} must be between {spec.min:g} and {spec.max:g}."
            continue
        clean[spec.name] = round(value) if spec.integer else value

    return clean, errors


def predict_price(values: dict[str, float]) -> float:
    frame = pd.DataFrame([[values[n] for n in FEATURE_NAMES]], columns=FEATURE_NAMES)
    return max(float(model.predict(frame)[0]), 0.0)


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #
def create_app() -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    @app.get("/")
    def home():
        return render_template("index.html", features=FEATURES, impact=FEATURE_IMPACT, author=AUTHOR)

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True) or request.form.to_dict()
        values, errors = validate(payload)
        if errors:
            return jsonify(success=False, errors=errors), 422

        price = predict_price(values)
        logger.info("Prediction served: %s -> %.0f", values, price)
        return jsonify(success=True, price=round(price, 2), formatted=f"${price:,.0f}", inputs=values)

    @app.get("/api/model-info")
    def model_info():
        return jsonify(
            model=type(model).__name__,
            n_features=len(FEATURES),
            features=[asdict(f) for f in FEATURES],
            impact=FEATURE_IMPACT,
            intercept=float(model.intercept_),
        )

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.errorhandler(404)
    def not_found(_):
        return jsonify(success=False, error="Resource not found."), 404

    @app.errorhandler(500)
    def server_error(exc):
        logger.exception("Unhandled error: %s", exc)
        return jsonify(success=False, error="Internal server error."), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=False)
