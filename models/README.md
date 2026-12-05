# Models

`python -m src.train` saves the best model here as `best_model.joblib`
(a full scikit-learn Pipeline: feature engineering, preprocessing and model).

The trained model is committed so the deployed Streamlit app can load it.
Re-create it any time by running the training script (about 1 minute); it needs scikit-learn 1.9.1, as pinned in requirements.txt.
