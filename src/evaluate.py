# src/evaluate.py
# Metrics computation, results aggregation, and confusion matrix plotting.

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)

from src import config
from src.utils import log_message, save_dataframe, save_json


LABEL_NAMES = ["negative", "neutral", "positive"]


# ── Per-run metrics ──────────────────────────────────────────

def compute_metrics(gold_labels, pred_labels):
    """Return a dict of accuracy, macro_f1, weighted_f1, per_class_f1."""
    acc        = accuracy_score(gold_labels, pred_labels)
    macro_f1   = f1_score(gold_labels, pred_labels, average="macro",    zero_division=0)
    weighted_f1 = f1_score(gold_labels, pred_labels, average="weighted", zero_division=0)
    per_class  = f1_score(gold_labels, pred_labels, average=None,        zero_division=0,
                          labels=[0, 1, 2])
    return {
        "accuracy":         round(float(acc), 4),
        "macro_f1":         round(float(macro_f1), 4),
        "weighted_f1":      round(float(weighted_f1), 4),
        "f1_negative":      round(float(per_class[0]), 4),
        "f1_neutral":       round(float(per_class[1]), 4),
        "f1_positive":      round(float(per_class[2]), 4),
    }


def evaluate_predictions(predictions_df):
    """Compute metrics from a predictions DataFrame."""
    return compute_metrics(
        predictions_df["gold_label"].tolist(),
        predictions_df["pred_label"].tolist(),
    )


# ── Confusion matrix ─────────────────────────────────────────

def plot_confusion_matrix(predictions_df, model_name, output_path):
    """Save a normalised confusion matrix PNG."""
    gold = predictions_df["gold_label"].tolist()
    pred = predictions_df["pred_label"].tolist()
    cm   = confusion_matrix(gold, pred, labels=[0, 1, 2], normalize="true")

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
    )
    plt.title(f"Confusion matrix — {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Gold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    log_message(f"Saved confusion matrix → {output_path}")


# ── Results aggregation ──────────────────────────────────────

def aggregate_results(all_results):
    """
    Aggregate per-seed metrics into mean ± std table.

    Args:
        all_results : list of dicts, each with keys:
            model_name, seed, data_fraction, metrics (dict from compute_metrics)

    Returns:
        by_seed_df    : one row per (model_name, seed)
        mean_std_df   : one row per model_name with mean ± std columns
        per_class_df  : per-class F1 aggregated
    """
    rows = []
    for r in all_results:
        row = {
            "model_name":    r["model_name"],
            "seed":          r["seed"],
            "data_fraction": r["data_fraction"],
        }
        row.update(r["metrics"])
        rows.append(row)

    by_seed_df = pd.DataFrame(rows)

    # Mean ± std across seeds (data_fraction == 1.0 only)
    main_df = by_seed_df[by_seed_df["data_fraction"] == 1.0]
    metric_cols = ["accuracy", "macro_f1", "weighted_f1",
                   "f1_negative", "f1_neutral", "f1_positive"]

    agg_rows = []
    for model_name, grp in main_df.groupby("model_name"):
        agg = {"model_name": model_name}
        for col in metric_cols:
            agg[f"{col}_mean"] = round(grp[col].mean(), 4)
            agg[f"{col}_std"]  = round(grp[col].std(),  4)
        agg_rows.append(agg)
    mean_std_df = pd.DataFrame(agg_rows)

    # Per-class F1 table
    per_class_df = main_df[["model_name", "seed", "f1_negative", "f1_neutral", "f1_positive"]]

    return by_seed_df, mean_std_df, per_class_df


def save_aggregated_results(all_results):
    """Compute and save all results tables to artifacts/tables/."""
    tables_dir = os.path.join(config.ARTIFACTS_DIR, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    by_seed_df, mean_std_df, per_class_df = aggregate_results(all_results)

    save_dataframe(by_seed_df,   os.path.join(tables_dir, "main_results_by_seed.csv"))
    save_dataframe(mean_std_df,  os.path.join(tables_dir, "main_results_mean_std.csv"))
    save_dataframe(per_class_df, os.path.join(tables_dir, "per_class_f1.csv"))

    log_message("Saved aggregated results tables.")
    return by_seed_df, mean_std_df, per_class_df


# ── Ablation: aspect conditioning ────────────────────────────

def save_ablation_category_conditioning(all_results):
    """
    Compare sentence_only vs category_concat vs category_pooling
    across seeds (data_fraction == 1.0).
    """
    tables_dir = os.path.join(config.ARTIFACTS_DIR, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    ablation_models = ["bert_sentence_only", "bert_category_concat", "bert_category_pooling"]
    rows = []
    for r in all_results:
        if r["model_name"] in ablation_models and r["data_fraction"] == 1.0:
            row = {"model_name": r["model_name"], "seed": r["seed"]}
            row.update(r["metrics"])
            rows.append(row)

    if not rows:
        log_message("No ablation data found — skipping category conditioning ablation table.")
        return

    df = pd.DataFrame(rows)
    save_dataframe(df, os.path.join(tables_dir, "ablation_category_conditioning.csv"))
    log_message("Saved ablation_category_conditioning.csv")


# ── Ablation: data fraction ───────────────────────────────────

def save_ablation_data_fraction(all_results):
    """Save data fraction ablation results and plot."""
    tables_dir  = os.path.join(config.ARTIFACTS_DIR, "tables")
    figures_dir = os.path.join(config.ARTIFACTS_DIR, "figures")
    os.makedirs(tables_dir,  exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    fraction_models = ["bert_sentence_only", "bert_category_concat", "bert_category_pooling"]
    rows = []
    for r in all_results:
        if r["model_name"] in fraction_models:
            row = {
                "model_name":    r["model_name"],
                "seed":          r["seed"],
                "data_fraction": r["data_fraction"],
            }
            row.update(r["metrics"])
            rows.append(row)

    if not rows:
        log_message("No data fraction ablation data found — skipping.")
        return

    df = pd.DataFrame(rows)
    save_dataframe(df, os.path.join(tables_dir, "ablation_data_fraction.csv"))

    # Plot: macro_f1 vs data_fraction per model (mean across seeds)
    agg = df.groupby(["model_name", "data_fraction"])["macro_f1"].mean().reset_index()
    plt.figure(figsize=(8, 5))
    for model_name, grp in agg.groupby("model_name"):
        plt.plot(grp["data_fraction"], grp["macro_f1"], marker="o", label=model_name)
    plt.xlabel("Training data fraction")
    plt.ylabel("Macro-F1 (mean over seeds)")
    plt.title("Data fraction ablation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "data_fraction_macro_f1.png"))
    plt.close()
    log_message("Saved data_fraction_macro_f1.png")