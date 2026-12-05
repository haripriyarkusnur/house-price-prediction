"""Compare regression models with 5-fold cross-validation, tune them, test the winner once.

Run from the project root:
    python -m src.train
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure  # draws charts straight to files, no windows
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.evaluate import (
    LAKH,
    format_inr,
    plot_actual_vs_predicted,
    plot_residuals,
    print_metrics,
    regression_metrics,
)
from src.preprocessing import (
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    build_preprocessor,
    clean_data,
    load_data,
    split_features_target,
)


def make_model(estimator, scale_numeric=True):
    """Preprocessing + estimator in one Pipeline, trained on log(price).

    Prices are right-skewed (a few flats cost crores). Learning log(price) makes a
    10% mistake on a ₹40 L flat and on a ₹4 Cr flat count the same. Predictions
    are turned back into rupees automatically, so every metric we report is in rupees.
    """
    pipeline = Pipeline(
        steps=[
            ("preprocess", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)


def candidate_models():
    """Each entry: (model, hyperparameter grid). Grid keys follow the Pipeline step names."""
    p = "regressor__model__"
    return {
        "Baseline (predict the mean)": (make_model(DummyRegressor()), {}),
        "Linear Regression": (make_model(LinearRegression()), {}),
        "Ridge": (make_model(Ridge()), {p + "alpha": [0.1, 1, 3, 10, 30]}),
        # Trees split on thresholds, so scaling changes nothing for them.
        "Decision Tree": (
            make_model(DecisionTreeRegressor(random_state=RANDOM_STATE), scale_numeric=False),
            {p + "max_depth": [8, 12, 16, None], p + "min_samples_leaf": [1, 5, 10]},
        ),
        # Many small trees, each one fixing the mistakes of the trees before it.
        "Gradient Boosting": (
            make_model(
                HistGradientBoostingRegressor(max_iter=500, random_state=RANDOM_STATE),
                scale_numeric=False,
            ),
            {p + "learning_rate": [0.05, 0.1], p + "max_leaf_nodes": [31, 63]},
        ),
    }


def compare_models(X_train, y_train):
    """Tune every candidate with GridSearchCV (5-fold) using ONLY the training set."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}

    for name, (model, grid) in candidate_models().items():
        start = time.perf_counter()
        search = GridSearchCV(
            model,
            param_grid=grid or [{}],
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        best = search.best_index_
        rows.append(
            {
                "model": name,
                "cv_mae": -search.cv_results_["mean_test_score"][best],
                "cv_mae_std": search.cv_results_["std_test_score"][best],
                "best_params": {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()},
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        fitted[name] = search.best_estimator_  # already refitted on the whole training set
        print(f"{name:<28} CV MAE {format_inr(rows[-1]['cv_mae']):>10}  "
              f"(± {format_inr(rows[-1]['cv_mae_std'])})  {rows[-1]['seconds']:>5}s")

    table = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    return table, fitted


def save_charts(table, y_test, y_pred):
    """Model comparison bars + test-set diagnostics, saved in reports/."""
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    ordered = table.sort_values("cv_mae", ascending=False)
    ax.barh(ordered["model"], ordered["cv_mae"] / LAKH, xerr=ordered["cv_mae_std"] / LAKH, color="#2e6b8a")
    ax.set_xlabel("Cross-validation MAE (₹ lakh, lower is better)")
    ax.set_title("Model comparison (5-fold CV on the training set)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison.png", dpi=150)

    fig = Figure(figsize=(13, 5))
    axes = fig.subplots(1, 2)
    plot_actual_vs_predicted(y_test, y_pred, ax=axes[0], title="Test set: actual vs predicted")
    plot_residuals(y_test, y_pred, ax=axes[1])
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "test_predictions.png", dpi=150)


def main():
    raw = load_data()
    df = clean_data(raw)
    print(f"Listings: {len(raw):,} raw -> {len(df):,} after cleaning")

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Training rows: {len(X_train):,}   Test rows (locked away): {len(X_test):,}\n")

    table, fitted = compare_models(X_train, y_train)
    best_name = table.loc[0, "model"]
    best_model = fitted[best_name]
    print(f"\nBest model by cross-validation: {best_name}  {table.loc[0, 'best_params']}")

    # The test set is used exactly once, for the model we already chose.
    y_pred = best_model.predict(X_test)
    test_metrics = regression_metrics(y_test, y_pred)
    print_metrics(test_metrics, title=f"\nFinal test-set result ({best_name}):")

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    save_charts(table, y_test, y_pred)
    (REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps({"model": best_name, **test_metrics}, indent=2)
    )
    print(f"\nSaved {MODELS_DIR / 'best_model.joblib'}")
    print(f"Saved {REPORTS_DIR / 'model_comparison.csv'}, test_metrics.json and 2 charts")


if __name__ == "__main__":
    main()
