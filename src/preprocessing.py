"""Load the India housing data, clean it, and build the preprocessing pipeline.

Everything that *learns* from data (locality averages, scaling) lives inside
scikit-learn transformers, so it is fitted only on training data, including
inside every cross-validation fold. That is how we avoid data leakage.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

CITIES = ["Bangalore", "Chennai", "Delhi", "Hyderabad", "Kolkata", "Mumbai"]
TARGET = "Price"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Price per square foot outside this range is almost certainly a typo in the listing
# (e.g. ₹50 crore for a 975 sq ft flat). These limits are fixed by hand, not learned
# from the data, so applying them before the split does not leak anything.
MIN_PRICE_PER_SQFT = 1_000
MAX_PRICE_PER_SQFT = 100_000

# 0 = absent, 1 = present, 9 = "not mentioned" in the listing
AMENITIES = [
    "MaintenanceStaff", "Gymnasium", "SwimmingPool", "LandscapedGardens", "JoggingTrack",
    "RainWaterHarvesting", "IndoorGames", "ShoppingMall", "Intercom", "SportsFacility", "ATM",
    "ClubHouse", "School", "24X7Security", "PowerBackup", "CarParking", "StaffQuarter",
    "Cafeteria", "MultipurposeRoom", "Hospital", "WashingMachine", "Gasconnection", "AC", "Wifi",
    "Children'splayarea", "LiftAvailable", "BED", "VaastuCompliant", "Microwave", "GolfCourse",
    "TV", "DiningTable", "Sofa", "Wardrobe", "Refrigerator",
]


def load_data(data_dir=DATA_DIR):
    """Read the six city CSVs into one table and add a City column."""
    data_dir = Path(data_dir)
    frames = []
    for city in CITIES:
        path = data_dir / f"{city}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find {path}.\n"
                "Download the dataset from Kaggle (see data/README.md) and put the CSVs in data/."
            )
        frame = pd.read_csv(path)
        frame["City"] = city
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def clean_data(df):
    """Rules that do not learn anything from the data, so they are safe before the split.

    1. Rename 'No. of Bedrooms' to 'BHK'.
    2. Drop exact duplicate listings (the same flat posted twice would otherwise
       end up in both the training set and the test set).
    3. 9 means 'not mentioned' for amenities, so it becomes missing (NaN), not the number 9.
    4. Drop listings with an impossible price per square foot (data-entry errors).
    """
    df = df.rename(columns={"No. of Bedrooms": "BHK"})
    df = df.drop_duplicates()
    df[AMENITIES] = df[AMENITIES].replace(9, np.nan)
    price_per_sqft = df[TARGET] / df["Area"]
    valid = price_per_sqft.between(MIN_PRICE_PER_SQFT, MAX_PRICE_PER_SQFT)
    return df[valid].reset_index(drop=True)


def split_features_target(df):
    """Return X (features) and y (target price in rupees)."""
    return df.drop(columns=[TARGET]), df[TARGET]


def add_features(X):
    """Feature engineering that uses only each flat's own row (no leakage possible).

    - Locality: 'City - Location', because the same area name can exist in two cities
    - LogArea: price grows with area in percentages, and we predict log(price)
    - AreaPerBHK: how spacious each bedroom is
    - AmenitiesListed: 1 if the listing mentions amenities at all
    - AmenityCount: how many amenities are present (0 if none are listed)
    """
    X = X.copy()
    X["Locality"] = X["City"] + " - " + X["Location"].str.strip()
    X["LogArea"] = np.log(X["Area"])
    X["AreaPerBHK"] = X["Area"] / X["BHK"]
    X["AmenitiesListed"] = X[AMENITIES].notna().any(axis=1).astype(int)
    X["AmenityCount"] = X[AMENITIES].fillna(0).sum(axis=1)
    return X.drop(columns=["Location"])


NUMERIC = ["Area", "LogArea", "BHK", "Resale", "AreaPerBHK", "AmenitiesListed", "AmenityCount", *AMENITIES]


def build_preprocessor(scale_numeric=True):
    """Feature engineering, then: numbers, City and Locality each get their own treatment."""
    # Missing amenity = "not mentioned". AmenitiesListed already records that, so 0 is safe.
    numeric_steps = [SimpleImputer(strategy="constant", fill_value=0)]
    if scale_numeric:
        numeric_steps.append(StandardScaler())

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", make_pipeline(*numeric_steps), NUMERIC),
            # 6 cities -> 6 yes/no columns.
            ("city", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["City"]),
            # 1,600+ localities would be 1,600 mostly-empty columns. Target encoding replaces
            # each locality with the average (log) price of its training flats instead.
            # It learns those averages with internal cross-fitting, so a flat never sees
            # its own price, and an unknown locality gets the overall average.
            (
                "locality",
                TargetEncoder(
                    target_type="continuous",
                    cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                ),
                ["Locality"],
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("add_features", FunctionTransformer(add_features)),
            ("columns", column_transformer),
        ]
    )
