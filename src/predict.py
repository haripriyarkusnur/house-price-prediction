"""Predict the price of one flat with the saved model.

Run from the project root (after `python -m src.train`):
    python -m src.predict --city Bangalore --location "Electronic City Phase 1" --area 1100 --bhk 2
"""

import argparse

import joblib
import numpy as np
import pandas as pd

from src.evaluate import format_inr
from src.preprocessing import AMENITIES, MODELS_DIR


def load_model():
    path = MODELS_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Train first: python -m src.train")
    return joblib.load(path)


def make_flat(city, location, area, bhk, resale=0, amenities=None):
    """One row with the same columns the model was trained on.

    amenities=None means the listing does not mention amenities (all missing),
    otherwise it is the list of amenities the flat has.
    """
    row = {"Area": area, "Location": location, "BHK": bhk, "Resale": resale, "City": city}
    for name in AMENITIES:
        row[name] = np.nan if amenities is None else float(name in amenities)
    return pd.DataFrame([row])


def predict_price(model, flat):
    return float(model.predict(flat)[0])


def main():
    parser = argparse.ArgumentParser(description="Predict a flat's price in rupees.")
    parser.add_argument("--city", default="Bangalore")
    parser.add_argument("--location", default="Electronic City Phase 1")
    parser.add_argument("--area", type=float, default=1100, help="area in sq ft")
    parser.add_argument("--bhk", type=int, default=2)
    parser.add_argument("--resale", type=int, default=0, help="1 = resale, 0 = new")
    args = parser.parse_args()

    flat = make_flat(args.city, args.location, args.area, args.bhk, args.resale)
    price = predict_price(load_model(), flat)
    print(f"{args.bhk} BHK, {args.area:,.0f} sq ft in {args.location}, {args.city}")
    print(f"Predicted price: {format_inr(price)}  (₹{price:,.0f})")


if __name__ == "__main__":
    main()
