# src/models_tfidf.py
# Baseline 1 : Majority class predictor
# Baseline 2 : TF-IDF (sentence only) + Logistic Regression

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.utils import log_message, save_dataframe


# ── Majority baseline ────────────────────────────────────────

def train_majority_baseline(train_df, test_df, prediction_path, seed):
    """
    Always predicts the most frequent label in the training set.
    No model is saved — it is fully determined by the training label distribution.
    """
    majority_label = int(train_df["label_id"].mode()[0])
    log_message(f"Majority baseline seed={seed}: majority label = {majority_label}")

    pred_labels = [majority_label] * len(test_df)
    confidences = [1.0] * len(test_df)

    predictions = pd.DataFrame({
        "sample_id":       test_df["sample_id"].tolist(),
        "sentence":        test_df["sentence"].tolist(),
        "aspect_category": test_df["aspect_category"].tolist(),
        "gold_label":      test_df["label_id"].tolist(),
        "pred_label":      pred_labels,
        "confidence":      confidences,
    })

    if prediction_path is not None:
        os.makedirs(os.path.dirname(prediction_path), exist_ok=True)
        save_dataframe(predictions, prediction_path)
        log_message(f"Saved majority predictions → {prediction_path}")

    return predictions


# ── TF-IDF + Logistic Regression ────────────────────────────

def train_tfidf_lr(train_df, val_df, test_df, model_dir, prediction_path, seed, data_fraction):
    """
    TF-IDF unigram+bigram on sentence text only, with balanced LR classifier.
    Vectorizer is fit on train only — no leakage.
    """
    os.makedirs(model_dir, exist_ok=True)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=20000)
    X_train = vectorizer.fit_transform(train_df["sentence"].tolist())
    X_val   = vectorizer.transform(val_df["sentence"].tolist())
    X_test  = vectorizer.transform(test_df["sentence"].tolist())

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    model.fit(X_train, train_df["label_id"].tolist())

    # Save model + vectorizer
    model_path = os.path.join(model_dir, f"tfidf_lr_seed{seed}.pkl")
    joblib.dump({"vectorizer": vectorizer, "model": model}, model_path)
    log_message(f"Saved TF-IDF+LR model → {model_path}")

    # Evaluate on test
    pred_labels  = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    confidences  = probabilities.max(axis=1)

    predictions = pd.DataFrame({
        "sample_id":       test_df["sample_id"].tolist(),
        "sentence":        test_df["sentence"].tolist(),
        "aspect_category": test_df["aspect_category"].tolist(),
        "gold_label":      test_df["label_id"].tolist(),
        "pred_label":      pred_labels.astype(int).tolist(),
        "confidence":      confidences.astype(float).tolist(),
    })

    if prediction_path is not None:
        os.makedirs(os.path.dirname(prediction_path), exist_ok=True)
        save_dataframe(predictions, prediction_path)
        log_message(f"Saved TF-IDF+LR predictions → {prediction_path}")

    return predictions