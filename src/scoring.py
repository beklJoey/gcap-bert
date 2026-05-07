# src/scoring.py
# Downstream weighted restaurant aspect scoring layer.
#
# MAMS does not have real restaurant_id or customer_type fields.
# These are simulated deterministically from sample_id for demonstration.
# The report must state this clearly.
#
# Score formula:
#   S_{r,c}     = sum(w_i * v_i) / sum(w_i)      weighted sentiment
#   C_{r,c}     = n / (n + k)                      sample-size confidence
#   Score_{r,c} = 50 + 50 * C_{r,c} * S_{r,c}     0–100 scale

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.utils import log_message, save_dataframe


# ── Simulation helpers ───────────────────────────────────────

_RESTAURANT_POOL = [f"R{i:03d}" for i in range(1, 21)]   # R001 … R020
_CUSTOMER_TYPES  = ["first_time", "returning"]


def _simulate_restaurant_id(sample_id):
    """Deterministically assign a fake restaurant_id from sample_id hash."""
    return _RESTAURANT_POOL[hash(sample_id) % len(_RESTAURANT_POOL)]


def _simulate_customer_type(sample_id):
    """Deterministically assign a fake customer_type from sample_id hash."""
    return _CUSTOMER_TYPES[hash(sample_id + "_ct") % 2]


def _enrich_predictions(predictions_df):
    """Add simulated restaurant_id and customer_type columns."""
    df = predictions_df.copy()
    df["restaurant_id"]  = df["sample_id"].apply(_simulate_restaurant_id)
    df["customer_type"]  = df["sample_id"].apply(_simulate_customer_type)
    df["customer_weight"] = df["customer_type"].map(config.CUSTOMER_WEIGHT)
    df["sentiment_value"] = df["pred_label"].map(
        {v: config.SENTIMENT_VALUE[k] for k, v in config.LABELS.items()}
    )
    return df


# ── Scoring formula ──────────────────────────────────────────

def _compute_score(group, k=config.SCORING_K):
    """
    Compute the weighted aspect score for a (restaurant, category) group.
    Returns a value in [0, 100]. Returns 50.0 if group is empty.
    """
    if len(group) == 0:
        return 50.0

    weights  = group["customer_weight"].values
    values   = group["sentiment_value"].values
    n        = len(group)

    weighted_sentiment = np.dot(weights, values) / weights.sum()
    confidence         = n / (n + k)
    score              = 50 + 50 * confidence * weighted_sentiment
    return round(float(np.clip(score, 0, 100)), 2)


# ── Public entry point ───────────────────────────────────────

def compute_and_save_scores(predictions_df, output_path=None):
    """
    Compute restaurant-level aspect scores from test predictions.

    Args:
        predictions_df : DataFrame with columns
            sample_id, aspect_category, pred_label, gold_label, confidence
        output_path    : CSV path; defaults to artifacts/tables/restaurant_aspect_scores.csv

    Returns:
        scores_df : wide DataFrame with one row per restaurant,
                    columns: restaurant_id, food, service, staff, price,
                             ambience, menu, place, miscellaneous, overall
    """
    if output_path is None:
        output_path = os.path.join(
            config.ARTIFACTS_DIR, "tables", "restaurant_aspect_scores.csv"
        )

    df = _enrich_predictions(predictions_df)

    records = []
    for restaurant_id, rest_grp in df.groupby("restaurant_id"):
        row = {"restaurant_id": restaurant_id, "n_reviews": len(rest_grp)}
        aspect_scores = []
        for cat in config.ASPECT_CATEGORIES:
            cat_grp = rest_grp[rest_grp["aspect_category"] == cat]
            score   = _compute_score(cat_grp)
            row[cat] = score
            if len(cat_grp) > 0:
                aspect_scores.append(score)
        # Overall = mean of available category scores
        row["overall"] = round(float(np.mean(aspect_scores)), 2) if aspect_scores else 50.0
        records.append(row)

    scores_df = pd.DataFrame(records).sort_values("overall", ascending=False).reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    save_dataframe(scores_df, output_path)
    log_message(f"Saved restaurant aspect scores → {output_path}")

    _plot_scores(scores_df)
    return scores_df


def _plot_scores(scores_df):
    """Bar chart of overall scores per restaurant."""
    figures_dir = os.path.join(config.ARTIFACTS_DIR, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    top = scores_df.head(10)
    plt.figure(figsize=(10, 5))
    sns.barplot(x="restaurant_id", y="overall", data=top, color="#4c72b0")
    plt.title("Top-10 restaurants by overall aspect score")
    plt.ylabel("Overall score (0–100)")
    plt.xlabel("Restaurant ID (simulated)")
    plt.ylim(0, 100)
    plt.tight_layout()
    path = os.path.join(figures_dir, "restaurant_aspect_score_example.png")
    plt.savefig(path)
    plt.close()
    log_message(f"Saved restaurant score plot → {path}")