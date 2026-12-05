# 🏠 House Price Prediction using Machine Learning (India)

Predict the price of a flat in **Bangalore, Chennai, Delhi, Hyderabad, Kolkata or Mumbai** from its
locality, area, BHK and amenities, then check whether an asking price looks fair in a small web app.
This is a **supervised regression** project built with scikit-learn and Streamlit.

**Result:** on a held-out test set of 5,762 listings that was used only once, the tuned
**Gradient Boosting** model's **typical error is 28.7%** of the price (median absolute percentage error).

**🔗 Live app: https://chaibreak-house-price.streamlit.app**

![App screenshot](reports/app.png)

## What this project shows

- Loading 6 city files into one table, and exploring prices, skew and messy listings
- Cleaning with fixed rules: duplicates, "9 = not mentioned", impossible price per sq ft
- A leakage-free **scikit-learn Pipeline**: feature engineering, scaling, **one-hot encoding** (City)
  and **target encoding** (1,600+ localities)
- Training on `log(price)` with `TransformedTargetRegressor`, while reporting every metric in ₹
- Comparing 5 models with **5-fold cross-validation** and **GridSearchCV**
- One final evaluation on a locked test set: MAE, RMSE, R², typical % error
- A **Streamlit** app: predicted price, likely range and an "is it overpriced?" check

## Results

Model selection used **5-fold cross-validation on the training set only** (23,047 listings),
scored by MAE (mean absolute error).

| Model | CV MAE | ± (std over folds) | Best hyperparameters |
|---|---:|---:|---|
| **Gradient Boosting** | **₹49.5 L** | ₹1.3 L | `learning_rate=0.05, max_leaf_nodes=63` |
| Decision Tree | ₹52.0 L | ₹1.3 L | `max_depth=8, min_samples_leaf=5` |
| Linear Regression | ₹52.7 L | ₹1.5 L | n/a |
| Ridge | ₹52.7 L | ₹1.5 L | `alpha=0.1` |
| Baseline (always predict the mean) | ₹67.1 L | ₹2.0 L | n/a |

**Final test set (5,762 listings, used once, Gradient Boosting):**

| Typical error | MAE | RMSE | R² |
|---:|---:|---:|---:|
| 28.7% | ₹53.8 L | ₹1.55 Cr | 0.300 |

![Test set](reports/test_predictions.png)

**How to read this honestly:**
- The **typical error (28.7%)** is the most useful number: half of all test flats are predicted closer than that.
- **MAE and RMSE look large** because a few listings cost tens of crores; one ₹20 Cr miss outweighs hundreds of small ones.
- **R² = 0.30 is low, and that's mostly the data.** Even flats in the same locality with the same BHK vary a lot.
  For example, 3BHK listings in Kolkata's New Town range from ₹1,114 to ₹98,630 per sq ft.
- Flats predicted at **more than double** their listed price are listed at about **39%** of their locality's usual
  price per sq ft: either real bargains or listing errors.

## Project structure

```
house-price-prediction/
├── app.py                # Streamlit web app
├── data/                 # the 6 city CSVs from Kaggle (CC0), see data/README.md
├── notebooks/
│   └── house_price_prediction.ipynb   # the full, explained workflow
├── src/
│   ├── preprocessing.py  # loading, cleaning, feature engineering, ColumnTransformer
│   ├── train.py          # model comparison, tuning, final test, saves the model + charts
│   ├── evaluate.py       # metrics, ₹ formatting (lakh / crore) and plots
│   └── predict.py        # predict one flat (used by the app and the command line)
├── models/               # best_model.joblib (created by training, used by the app)
├── reports/              # model comparison, test metrics, charts
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

## Run it yourself

Windows (PowerShell), Python 3.13:

```powershell
git clone https://github.com/ChaiBreakEngineer/house-price-prediction.git
cd house-price-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux: use `source .venv/bin/activate` instead of the activate line.

1. **Data and model are included**, so you can open the app right away. See [data/README.md](data/README.md) for the source.
2. **Re-train and compare models** (about 1 minute):
   ```powershell
   python -m src.train
   ```
3. **Open the app:**
   ```powershell
   streamlit run app.py
   ```
4. **Or predict from the command line:**
   ```powershell
   python -m src.predict --city Bangalore --location "Electronic City Phase 1" --area 1100 --bhk 2
   ```
5. **Explore the notebook:** open `notebooks/house_price_prediction.ipynb`, select the `.venv` kernel and click **Run All**.

## How leakage is prevented

- Cleaning rules (duplicates, "9 = not mentioned", price per sq ft between ₹1,000 and ₹1,00,000) are fixed by hand,
  so nothing is learned from the data before the split.
- The test set is split off first and used only once, for the already-chosen model.
- Scaling and the locality averages of target encoding are learned inside the `Pipeline`, so in cross-validation they
  come from the training folds only. Target encoding also cross-fits internally, so a flat never sees its own price.
- Feature engineering uses only each flat's own row.

## Limitations

- **2020 asking prices**, not today's prices and not final sale prices. Do not use this to value a real flat.
- Listings are noisy and some are clearly wrong; 71% of the cleaned listings don't mention amenities at all.
- Localities with only a few listings get an estimate close to their city's average.
- The test metrics come from one random split.

## Future improvements

- Use price per sq ft as the target, or add locality-level features (metro distance, IT parks)
- LightGBM / CatBoost with native categorical support
- Repeated cross-validation for more reliable estimates

## Dataset

Ruchi Bhatia, [Housing Prices in Metropolitan Areas of India](https://www.kaggle.com/datasets/ruchi798/housing-prices-in-metropolitan-areas-of-india),
Kaggle, CC0: Public Domain.
