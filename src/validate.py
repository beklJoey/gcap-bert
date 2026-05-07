# src/validate.py
# Two-pass validation for MAMS-ACSA data.
# Pass 1 (validate_raw)      — called right after parsing
# Pass 2 (validate_filtered) — called after conflict rows are removed

import os

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, safe for headless runs
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config
from src.utils import log_message, save_dataframe


# ── helpers ─────────────────────────────────────────────────

def _ensure_dirs():
    os.makedirs(os.path.join(config.ARTIFACTS_DIR, "tables"),  exist_ok=True)
    os.makedirs(os.path.join(config.ARTIFACTS_DIR, "figures"), exist_ok=True)


def _plot_label_distribution(counts_df, title, path):
    plt.figure(figsize=(6, 4))
    sns.barplot(
        x="polarity", y="count", data=counts_df,
        order=["negative", "neutral", "positive"],
        palette=["#a32d2d", "#888780", "#3b6d11"],
    )
    plt.title(title)
    plt.ylabel("Count")
    plt.xlabel("Polarity")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_category_distribution(df, title, path):
    counts = df["aspect_category"].value_counts().reset_index()
    counts.columns = ["aspect_category", "count"]
    plt.figure(figsize=(8, 4))
    sns.barplot(x="aspect_category", y="count", data=counts, color="#4c72b0")
    plt.title(title)
    plt.ylabel("Count")
    plt.xlabel("Aspect category")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# ── Pass 1: raw validation ───────────────────────────────────

def validate_raw(df):
    """Validate the raw parsed DataFrame and save statistics."""
    _ensure_dirs()

    report = {
        "total_rows":            len(df),
        "empty_sentence_count":  int(
            df["sentence"].isna().sum() +
            (df["sentence"].astype(str).str.strip() == "").sum()
        ),
        "empty_category_count":  int(
            df["aspect_category"].isna().sum() +
            (df["aspect_category"].astype(str).str.strip() == "").sum()
        ),
        "unknown_polarity_count": int(
            (~df["polarity"].isin(list(config.LABELS.keys()))).sum()
        ),
        "duplicate_sample_ids":  int(df.duplicated(subset=["sample_id"]).sum()),
    }

    label_dist = (
        df["polarity"].value_counts()
        .reindex(["negative", "neutral", "positive"], fill_value=0)
        .reset_index()
    )
    label_dist.columns = ["polarity", "count"]

    category_dist = df["aspect_category"].value_counts().reset_index()
    category_dist.columns = ["aspect_category", "count"]

    split_dist = df["original_split"].value_counts().reset_index()
    split_dist.columns = ["split", "count"]

    # Save tables
    save_dataframe(pd.DataFrame([report]),
                   os.path.join(config.ARTIFACTS_DIR, "tables", "dataset_statistics_raw.csv"))
    save_dataframe(label_dist,
                   os.path.join(config.ARTIFACTS_DIR, "tables", "label_distribution_raw.csv"))
    save_dataframe(category_dist,
                   os.path.join(config.ARTIFACTS_DIR, "tables", "category_distribution_raw.csv"))
    save_dataframe(split_dist,
                   os.path.join(config.ARTIFACTS_DIR, "tables", "split_distribution_raw.csv"))

    # Save figures
    _plot_label_distribution(
        label_dist, "Raw label distribution",
        os.path.join(config.ARTIFACTS_DIR, "figures", "label_distribution_raw.png"),
    )
    _plot_category_distribution(
        df, "Raw aspect category distribution",
        os.path.join(config.ARTIFACTS_DIR, "figures", "category_distribution_raw.png"),
    )

    log_message(f"[validate_raw] {report}")
    return report


# ── Filtering ────────────────────────────────────────────────

def filter_and_save(df):
    """
    Keep only rows with valid polarity labels.
    MAMS-ACSA does not use 'conflict', but we filter defensively.
    Saves the filtered CSV and returns the filtered DataFrame.
    """
    filtered = df[df["polarity"].isin(config.LABELS.keys())].copy()
    filtered = filtered.reset_index(drop=True)
    save_dataframe(filtered, config.PROCESSED_FILTERED_PATH)
    log_message(
        f"[filter] Kept {len(filtered)} / {len(df)} rows "
        f"(removed {len(df) - len(filtered)} rows with unknown polarity)."
    )
    return filtered


# ── Pass 2: filtered validation ──────────────────────────────

def validate_filtered(df):
    """Validate the filtered DataFrame and save statistics."""
    _ensure_dirs()

    report = {
        "total_rows":           len(df),
        "null_sentence":        int(df["sentence"].isna().sum()),
        "null_category":        int(df["aspect_category"].isna().sum()),
        "duplicate_sample_ids": int(df.duplicated(subset=["sample_id"]).sum()),
        "only_allowed_labels":  int(df["polarity"].isin(config.LABELS.keys()).all()),
        "train_count":          int((df["original_split"] == "train").sum()),
        "val_count":            int((df["original_split"] == "val").sum()),
        "test_count":           int((df["original_split"] == "test").sum()),
    }

    label_dist = (
        df["polarity"].value_counts()
        .reindex(["negative", "neutral", "positive"], fill_value=0)
        .reset_index()
    )
    label_dist.columns = ["polarity", "count"]

    category_dist = df["aspect_category"].value_counts().reset_index()
    category_dist.columns = ["aspect_category", "count"]

    # Per-category label distribution
    cat_label_dist = (
        df.groupby(["aspect_category", "polarity"])
        .size()
        .reset_index(name="count")
    )

    # Save tables
    save_dataframe(pd.DataFrame([report]),
                   os.path.join(config.ARTIFACTS_DIR, "tables", "dataset_statistics_filtered.csv"))
    save_dataframe(label_dist,
                   os.path.join(config.ARTIFACTS_DIR, "tables", "label_distribution_filtered.csv"))
    save_dataframe(category_dist,
                   os.path.join(config.ARTIFACTS_DIR, "tables", "category_distribution_filtered.csv"))
    save_dataframe(cat_label_dist,
                   os.path.join(config.ARTIFACTS_DIR, "tables", "category_label_distribution.csv"))

    # Save figures
    _plot_label_distribution(
        label_dist, "Filtered label distribution",
        os.path.join(config.ARTIFACTS_DIR, "figures", "label_distribution_filtered.png"),
    )
    _plot_category_distribution(
        df, "Filtered aspect category distribution",
        os.path.join(config.ARTIFACTS_DIR, "figures", "category_distribution_filtered.png"),
    )

    log_message(f"[validate_filtered] {report}")
    return report