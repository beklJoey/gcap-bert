# src/visualise.py
# Generates all figures required for the report.
#
# Figures produced:
#   1. model_comparison_macro_f1.png     — main results bar chart (all models)
#   2. bert_variants_ablation.png        — Model 3/4/5 ablation bar chart
#   3. confusion_matrix_{model}.png      — per-model confusion matrices
#   4. per_category_f1.png               — per-category F1 for Model 3 vs Model 5
#   5. data_fraction_macro_f1.png        — data fraction ablation line chart
#   6. restaurant_aspect_score_example.png — downstream scoring bar chart
#   7. label_distribution_filtered.png  — dataset label distribution
#   8. category_distribution_filtered.png — dataset category distribution

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src import config
from src.utils import log_message

# ── Style ────────────────────────────────────────────────────
PALETTE = {
    "majority":               "#b0b0b0",
    "tfidf_lr":               "#8ecae6",
    "bert_sentence_only":     "#219ebc",
    "bert_category_concat":   "#fb8500",
    "bert_category_pooling":  "#ffb703",
    "gcap_bert":              "#e63946",
}
LABEL_NAMES = {
    "majority":               "Majority",
    "tfidf_lr":               "TF-IDF + LR",
    "bert_sentence_only":     "BERT Sentence-Only",
    "bert_category_concat":   "BERT Category-Concat",
    "bert_category_pooling":  "BERT Category-Pooling",
    "gcap_bert":              "GCAP-BERT (Model 5)",
}
MODEL_ORDER = [
    "majority",
    "tfidf_lr",
    "bert_sentence_only",
    "bert_category_concat",
    "bert_category_pooling",
    "gcap_bert",
]

FIGURES_DIR = os.path.join(config.ARTIFACTS_DIR, "figures")
TABLES_DIR  = os.path.join(config.ARTIFACTS_DIR, "tables")


def _ensure_dirs():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR,  exist_ok=True)


# ── Figure 1: Main model comparison bar chart ─────────────────

def plot_model_comparison(mean_std_csv=None):
    """
    Bar chart of Macro-F1 for all models with error bars (mean ± std).
    This is the most important figure in the Results section.
    """
    _ensure_dirs()
    if mean_std_csv is None:
        mean_std_csv = os.path.join(TABLES_DIR, "main_results_mean_std.csv")

    if not os.path.exists(mean_std_csv):
        log_message(f"[visualise] {mean_std_csv} not found — skipping model comparison plot.")
        return

    df = pd.read_csv(mean_std_csv)

    # Filter to models in MODEL_ORDER that exist in df
    present = [m for m in MODEL_ORDER if m in df["model_name"].values]
    df = df[df["model_name"].isin(present)].copy()
    df["model_name"] = pd.Categorical(df["model_name"], categories=present, ordered=True)
    df = df.sort_values("model_name")

    labels  = [LABEL_NAMES.get(m, m) for m in df["model_name"]]
    means   = df["macro_f1_mean"].values
    stds    = df["macro_f1_std"].values
    colors  = [PALETTE.get(m, "#555555") for m in df["model_name"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4,
                  color=colors, edgecolor="white", linewidth=0.8,
                  error_kw={"elinewidth": 1.5, "ecolor": "#333333"})

    # Value labels on bars
    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.005,
            f"{mean:.3f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_title("Model comparison — Macro-F1 (mean ± std, 3 seeds)", fontsize=12)
    ax.axhline(y=0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "model_comparison_macro_f1.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")


# ── Figure 2: BERT variants ablation (Model 3/4/5 only) ───────

def plot_bert_variants_ablation(mean_std_csv=None):
    """
    Bar chart focusing on the three BERT category-aware variants.
    Shows the progressive improvement: concat → pooling → GCAP-BERT.
    """
    _ensure_dirs()
    if mean_std_csv is None:
        mean_std_csv = os.path.join(TABLES_DIR, "main_results_mean_std.csv")

    if not os.path.exists(mean_std_csv):
        log_message(f"[visualise] {mean_std_csv} not found — skipping BERT variants plot.")
        return

    df  = pd.read_csv(mean_std_csv)
    variants = ["bert_category_concat", "bert_category_pooling", "gcap_bert"]
    df  = df[df["model_name"].isin(variants)].copy()
    df["model_name"] = pd.Categorical(df["model_name"], categories=variants, ordered=True)
    df  = df.sort_values("model_name")

    labels = [LABEL_NAMES.get(m, m) for m in df["model_name"]]
    means  = df["macro_f1_mean"].values
    stds   = df["macro_f1_std"].values
    colors = [PALETTE.get(m, "#555555") for m in df["model_name"]]

    fig, ax = plt.subplots(figsize=(7, 4))
    x    = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=5,
                  color=colors, edgecolor="white", linewidth=0.8,
                  error_kw={"elinewidth": 1.5, "ecolor": "#333333"})

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.003,
            f"{mean:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10, ha="right", fontsize=10)
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_ylim(0.7, 0.88)
    ax.set_title("Ablation: category-aware BERT variants", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, "bert_variants_ablation.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")


# ── Figure 3: Confusion matrix ────────────────────────────────

def plot_confusion_matrix(predictions_df, model_name, output_path=None):
    """Normalised confusion matrix for a given model's predictions."""
    _ensure_dirs()
    if output_path is None:
        output_path = os.path.join(FIGURES_DIR, f"confusion_matrix_{model_name}.png")

    label_names = ["negative", "neutral", "positive"]
    gold = predictions_df["gold_label"].tolist()
    pred = predictions_df["pred_label"].tolist()
    cm   = confusion_matrix(gold, pred, labels=[0, 1, 2], normalize="true")

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("Gold", fontsize=10)
    ax.set_title(f"Confusion matrix — {LABEL_NAMES.get(model_name, model_name)}", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {output_path}")


# ── Figure 4: Per-category F1 comparison ─────────────────────

def plot_per_category_f1(predictions_dir=None):
    """
    Per-category F1 comparison between category_concat (Model 3) and
    gcap_bert (Model 5), averaged across seeds.
    """
    _ensure_dirs()
    if predictions_dir is None:
        predictions_dir = os.path.join(config.ARTIFACTS_DIR, "predictions")

    from sklearn.metrics import f1_score

    categories = config.ASPECT_CATEGORIES
    models_to_plot = {
        "bert_category_concat": "BERT Category-Concat",
        "gcap_bert":            "GCAP-BERT (Model 5)",
    }

    results = {m: {cat: [] for cat in categories} for m in models_to_plot}

    for model_key in models_to_plot:
        for seed in config.SEEDS:
            path = os.path.join(predictions_dir, f"{model_key}_seed{seed}_test.csv")
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            for cat in categories:
                cat_df = df[df["aspect_category"] == cat]
                if len(cat_df) == 0:
                    continue
                f1 = f1_score(
                    cat_df["gold_label"], cat_df["pred_label"],
                    average="macro", zero_division=0
                )
                results[model_key][cat].append(f1)

    # Check we have data
    has_data = any(
        len(v) > 0
        for m in results for v in results[m].values()
    )
    if not has_data:
        log_message("[visualise] No per-category data found — skipping per_category_f1 plot.")
        return

    # Compute means
    cat_means = {}
    for model_key in models_to_plot:
        cat_means[model_key] = [
            np.mean(results[model_key][cat]) if results[model_key][cat] else 0.0
            for cat in categories
        ]

    x      = np.arange(len(categories))
    width  = 0.35
    colors = [PALETTE["bert_category_concat"], PALETTE["gcap_bert"]]

    fig, ax = plt.subplots(figsize=(11, 5))
    for idx, (model_key, label) in enumerate(models_to_plot.items()):
        offset = (idx - 0.5) * width
        ax.bar(x + offset, cat_means[model_key], width,
               label=label, color=colors[idx], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in categories], rotation=20, ha="right")
    ax.set_ylabel("Macro-F1", fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-category Macro-F1: Category-Concat vs GCAP-BERT", fontsize=12)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, "per_category_f1.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")

    # Save table too
    table = pd.DataFrame(cat_means, index=categories)
    table.index.name = "aspect_category"
    table.to_csv(os.path.join(TABLES_DIR, "per_category_f1_comparison.csv"))


# ── Figure 5: Data fraction ablation ─────────────────────────

def plot_data_fraction_curve(ablation_csv=None):
    """Line chart: Macro-F1 vs training data fraction per model."""
    _ensure_dirs()
    if ablation_csv is None:
        ablation_csv = os.path.join(TABLES_DIR, "ablation_data_fraction.csv")

    if not os.path.exists(ablation_csv):
        log_message(f"[visualise] {ablation_csv} not found — skipping data fraction plot.")
        return

    df = pd.read_csv(ablation_csv)
    if df.empty:
        return

    agg = df.groupby(["model_name", "data_fraction"])["macro_f1"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, grp in agg.groupby("model_name"):
        color = PALETTE.get(model_name, "#555555")
        label = LABEL_NAMES.get(model_name, model_name)
        ax.plot(grp["data_fraction"] * 100, grp["macro_f1"],
                marker="o", label=label, color=color, linewidth=2)

    ax.set_xlabel("Training data fraction (%)", fontsize=11)
    ax.set_ylabel("Macro-F1 (mean over seeds)", fontsize=11)
    ax.set_title("Effect of training data size on Macro-F1", fontsize=12)
    ax.legend(fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, "data_fraction_macro_f1.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")


# ── Figure 6: Restaurant aspect scoring ──────────────────────

def plot_restaurant_scores(scores_csv=None):
    """Bar chart of restaurant aspect scores for top restaurants."""
    _ensure_dirs()
    if scores_csv is None:
        scores_csv = os.path.join(TABLES_DIR, "restaurant_aspect_scores.csv")

    if not os.path.exists(scores_csv):
        log_message(f"[visualise] {scores_csv} not found — skipping restaurant scores plot.")
        return

    df   = pd.read_csv(scores_csv).head(5)
    cats = [c for c in config.ASPECT_CATEGORIES if c in df.columns]

    x     = np.arange(len(cats))
    width = 0.15
    colors = plt.cm.Set2(np.linspace(0, 1, len(df)))

    fig, ax = plt.subplots(figsize=(10, 5))
    for idx, (_, row) in enumerate(df.iterrows()):
        offset = (idx - len(df) / 2) * width
        ax.bar(x + offset, [row[c] for c in cats], width,
               label=row["restaurant_id"], color=colors[idx], edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in cats], fontsize=10)
    ax.set_ylabel("Aspect score (0–100)", fontsize=11)
    ax.set_ylim(0, 100)
    ax.axhline(50, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_title("Restaurant-level aspect scores (simulated, top-5)", fontsize=12)
    ax.legend(title="Restaurant ID", fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, "restaurant_aspect_score_example.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")


# ── Figure 7: Label distribution ─────────────────────────────

def plot_label_distribution(filtered_csv=None):
    """Bar chart of label distribution in the filtered dataset."""
    _ensure_dirs()
    if filtered_csv is None:
        filtered_csv = os.path.join(TABLES_DIR, "label_distribution_filtered.csv")

    if not os.path.exists(filtered_csv):
        log_message(f"[visualise] {filtered_csv} not found — skipping label distribution plot.")
        return

    df = pd.read_csv(filtered_csv)
    df = df[df["polarity"].isin(["negative", "neutral", "positive"])]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors  = {"negative": "#a32d2d", "neutral": "#888780", "positive": "#3b6d11"}
    order   = ["negative", "neutral", "positive"]
    df_plot = df.set_index("polarity").reindex(order).reset_index()

    ax.bar(df_plot["polarity"], df_plot["count"],
           color=[colors[p] for p in df_plot["polarity"]], edgecolor="white")
    for _, row in df_plot.iterrows():
        ax.text(row["polarity"], row["count"] + 30, str(int(row["count"])),
                ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("MAMS-ACSA label distribution (filtered)", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, "label_distribution_filtered.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")


# ── Figure 8: Category distribution ──────────────────────────

def plot_category_distribution(filtered_csv=None):
    """Bar chart of aspect category distribution."""
    _ensure_dirs()
    if filtered_csv is None:
        filtered_csv = os.path.join(TABLES_DIR, "category_distribution_filtered.csv")

    if not os.path.exists(filtered_csv):
        log_message(f"[visualise] {filtered_csv} not found — skipping category distribution plot.")
        return

    df = pd.read_csv(filtered_csv)

    fig, ax = plt.subplots(figsize=(9, 4))
    df_sorted = df.sort_values("count", ascending=False)
    ax.bar(df_sorted["aspect_category"], df_sorted["count"],
           color="#4c72b0", edgecolor="white")

    for _, row in df_sorted.iterrows():
        ax.text(row["aspect_category"], row["count"] + 20, str(int(row["count"])),
                ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Count", fontsize=11)
    ax.set_xlabel("Aspect category", fontsize=11)
    ax.set_title("MAMS-ACSA aspect category distribution", fontsize=12)
    plt.xticks(rotation=20, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out = os.path.join(FIGURES_DIR, "category_distribution_filtered.png")
    plt.savefig(out, dpi=150)
    plt.close()
    log_message(f"[visualise] Saved → {out}")


# ── Master function: generate all figures ────────────────────

def generate_all_figures(all_results=None, all_predictions=None):
    """
    Called from main.py at the end of the pipeline.
    Generates all report figures from saved CSV files.
    """
    log_message("[visualise] Generating all report figures...")

    plot_label_distribution()
    plot_category_distribution()
    plot_model_comparison()
    plot_bert_variants_ablation()
    plot_data_fraction_curve()
    plot_per_category_f1()
    plot_restaurant_scores()

    log_message("[visualise] All figures generated.")