# main.py
# Single entry point. Autograder runs: python main.py
# No manual intervention required.
#
# Execution order:
#   1.  Startup          — directories, seed, config
#   2.  Data check       — verify MAMS XML files exist
#   3.  Parse            — XML → CSV
#   4.  Validate (raw)   — statistics + figures
#   5.  Filter           — remove unknown polarities
#   6.  Validate (filtered)
#   7.  Storage          — save to SQLite
#   8.  Main loop        — for each seed:
#                            majority / TF-IDF+LR / BERT x3
#   9.  Ablation         — category conditioning + data fraction
#   10. Scoring layer    — restaurant aspect scores
#   11. Failure analysis — misclassification cases
#   12. Summary          — run_summary.json + artifact list
 
import os
import sys
from datetime import datetime
 
import pandas as pd
 
from src import config
from src.utils import (
    create_directories,
    set_global_seed,
    log_message,
    save_json,
    timer,
)
from src.parse_mams import parse_and_save, load_split_dfs
from src.validate import validate_raw, filter_and_save, validate_filtered
from src.storage import SQLiteStorage
from src.features import compute_class_weights
from src.models_tfidf import train_majority_baseline, train_tfidf_lr
from src.models_bert import train_bert_model
from src.models_bert_v2 import train_gcap_bert
from src.evaluate import (
    evaluate_predictions,
    plot_confusion_matrix,
    save_aggregated_results,
    save_ablation_category_conditioning,
    save_ablation_data_fraction,
)
from src.scoring import compute_and_save_scores
from src.failure_analysis import generate_failure_cases
from src.visualise import generate_all_figures
 
 
# ── 1. Startup ───────────────────────────────────────────────
 
def startup():
    dirs = [
        os.path.join(config.ARTIFACTS_DIR, "tables"),
        os.path.join(config.ARTIFACTS_DIR, "figures"),
        os.path.join(config.ARTIFACTS_DIR, "logs"),
        os.path.join(config.ARTIFACTS_DIR, "models"),
        os.path.join(config.ARTIFACTS_DIR, "predictions"),
        "data/processed",
        config.SPLITS_DIR,
    ]
    create_directories(dirs)
    set_global_seed(42)
    log_message("=" * 60)
    log_message("MAMS-ACSA Aspect Category Sentiment Classification")
    log_message(f"FAST_MODE = {config.FAST_MODE}")
    log_message("=" * 60)
 
 
# ── 2. Data check ────────────────────────────────────────────
 
def check_data():
    missing = [
        path for path in config.EXPECTED_RAW_FILES.values()
        if not os.path.exists(path)
    ]
    if missing:
        log_message("ERROR: Missing MAMS-ACSA raw files:")
        for p in missing:
            log_message(f"  {p}")
        log_message("Download from: https://github.com/siat-nlp/MAMS-for-ABSA")
        sys.exit(1)
 
    if os.path.exists(config.PROCESSED_FILTERED_PATH):
        log_message(f"Found processed CSV: {config.PROCESSED_FILTERED_PATH}")
        return "processed_csv"
 
    log_message("Raw XML files found — will parse from scratch.")
    return "xml"
 
 
# ── 3–7. Data pipeline ───────────────────────────────────────
 
def build_data_pipeline(data_source):
    if data_source == "xml":
        log_message("Parsing MAMS-ACSA XML files...")
        with timer("Parsing"):
            raw_df = parse_and_save()
        log_message(f"Parsed {len(raw_df)} rows.")
 
        validate_raw(raw_df)
        filtered_df = filter_and_save(raw_df)
    else:
        log_message("Loading pre-processed filtered CSV...")
        filtered_df = pd.read_csv(config.PROCESSED_FILTERED_PATH)
 
    validate_filtered(filtered_df)
 
    # SQLite storage
    db = SQLiteStorage(config.DB_PATH)
    db.save_samples(filtered_df)
    db.close()
 
    log_message(f"Filtered dataset: {len(filtered_df)} samples.")
    log_message(f"  train: {(filtered_df['original_split']=='train').sum()}")
    log_message(f"  val:   {(filtered_df['original_split']=='val').sum()}")
    log_message(f"  test:  {(filtered_df['original_split']=='test').sum()}")
 
    return filtered_df
 
 
# ── 8. Training loop ─────────────────────────────────────────
 
def _load_if_cached(pred_path, label):
    """Return DataFrame loaded from pred_path if it exists, else None."""
    if os.path.exists(pred_path):
        log_message(f"[SKIP] {label} — predictions already exist, loading {pred_path}")
        return pd.read_csv(pred_path)
    return None


def run_training_loop(filtered_df, seeds, data_fractions):
    """
    For each seed:
      - Majority baseline
      - TF-IDF + LR
      - BERT sentence_only
      - BERT category_concat
      - BERT category_pooling (Model 4)
    For data fraction ablation:
      - BERT sentence_only + category_concat + category_pooling
        at each fraction
    """
    # MAMS has official splits — load them once (same across seeds)
    train_df_full, val_df, test_df = load_split_dfs(filtered_df)
 
    all_results        = []   # list of {model_name, seed, data_fraction, metrics}
    all_predictions    = []   # list of DataFrames (for failure analysis)
 
    preds_dir  = os.path.join(config.ARTIFACTS_DIR, "predictions")
    models_dir = os.path.join(config.ARTIFACTS_DIR, "models")
 
    bert_modes = ["sentence_only", "category_concat", "category_pooling"]
 
    for seed in seeds:
        set_global_seed(seed)
        log_message(f"\n{'='*50}")
        log_message(f"Seed {seed}")
        log_message(f"{'='*50}")
 
        # Class weights from full training set (recomputed per seed for consistency)
        cw_tensor, cw_dict = compute_class_weights(train_df_full["label_id"].tolist())
        log_message(f"Class weights: {cw_dict}")
 
        # ── Majority baseline ────────────────────────────────
        maj_pred_path = os.path.join(preds_dir, f"majority_seed{seed}_test.csv")
        maj_preds = _load_if_cached(maj_pred_path, f"majority seed={seed}")
        if maj_preds is None:
            maj_preds = train_majority_baseline(train_df_full, test_df, maj_pred_path, seed)
        maj_preds["model_name"] = "majority"
        maj_preds["seed"]       = seed
        all_predictions.append(maj_preds)
        all_results.append({
            "model_name": "majority", "seed": seed, "data_fraction": 1.0,
            "metrics": evaluate_predictions(maj_preds),
        })
 
        # ── TF-IDF + LR ──────────────────────────────────────
        tfidf_model_dir  = os.path.join(models_dir, f"tfidf_lr_seed{seed}")
        tfidf_pred_path  = os.path.join(preds_dir,  f"tfidf_lr_seed{seed}_test.csv")
        tfidf_preds = _load_if_cached(tfidf_pred_path, f"tfidf_lr seed={seed}")
        if tfidf_preds is None:
            tfidf_preds = train_tfidf_lr(
                train_df_full, val_df, test_df,
                tfidf_model_dir, tfidf_pred_path, seed, 1.0,
            )
        tfidf_preds["model_name"] = "tfidf_lr"
        tfidf_preds["seed"]       = seed
        all_predictions.append(tfidf_preds)
        all_results.append({
            "model_name": "tfidf_lr", "seed": seed, "data_fraction": 1.0,
            "metrics": evaluate_predictions(tfidf_preds),
        })
 
        # ── BERT models (full data) ───────────────────────────
        for mode in bert_modes:
            model_name   = f"bert_{mode}"
            bert_model_dir = os.path.join(models_dir, f"{model_name}_seed{seed}")
            bert_pred_path = os.path.join(preds_dir,  f"{model_name}_seed{seed}_test.csv")

            preds = _load_if_cached(bert_pred_path, f"{model_name} seed={seed}")
            if preds is None:
                with timer(f"{model_name} seed={seed}"):
                    preds = train_bert_model(
                        mode, train_df_full, val_df, test_df,
                        bert_model_dir, bert_pred_path,
                        seed=seed, data_fraction=1.0,
                        class_weights_tensor=cw_tensor,
                    )

            preds["model_name"] = model_name
            preds["seed"]       = seed
            all_predictions.append(preds)
            all_results.append({
                "model_name": model_name, "seed": seed, "data_fraction": 1.0,
                "metrics": evaluate_predictions(preds),
            })
 
            # Confusion matrix for category_pooling (main model)
            if mode == "category_pooling":
                cm_path = os.path.join(
                    config.ARTIFACTS_DIR, "figures",
                    f"confusion_matrix_{model_name}_seed{seed}.png",
                )
                plot_confusion_matrix(preds, model_name, cm_path)

        # ── Model 5: GCAP-BERT (full data) ───────────────────
        gcap_model_dir  = os.path.join(models_dir, f"gcap_bert_seed{seed}")
        gcap_pred_path  = os.path.join(preds_dir,  f"gcap_bert_seed{seed}_test.csv")
        warmstart_checkpoint = os.path.join(models_dir, f"bert_category_concat_seed{seed}")

        gcap_preds = _load_if_cached(gcap_pred_path, f"gcap_bert seed={seed}")
        if gcap_preds is None:
            with timer(f"gcap_bert seed={seed}"):
                gcap_preds = train_gcap_bert(
                    train_df_full, val_df, test_df,
                    gcap_model_dir, gcap_pred_path,
                    seed=seed, data_fraction=1.0,
                    class_weights_tensor=cw_tensor,
                    warmstart_checkpoint=warmstart_checkpoint,
                )

        gcap_preds["model_name"] = "gcap_bert"
        gcap_preds["seed"]       = seed
        all_predictions.append(gcap_preds)
        all_results.append({
            "model_name": "gcap_bert", "seed": seed, "data_fraction": 1.0,
            "metrics": evaluate_predictions(gcap_preds),
        })

        cm_path = os.path.join(
            config.ARTIFACTS_DIR, "figures",
            f"confusion_matrix_gcap_bert_seed{seed}.png",
        )
        plot_confusion_matrix(gcap_preds, "gcap_bert", cm_path)

        # ── Data fraction ablation ────────────────────────────
        for fraction in data_fractions:
            if fraction == 1.0:
                continue   # already done above
 
            n_train = max(1, int(len(train_df_full) * fraction))
            train_subset = (
                train_df_full
                .groupby("label_id", group_keys=False)
                .apply(lambda g: g.sample(
                    min(len(g), max(1, int(len(g) * fraction))),
                    random_state=seed,
                ))
                .reset_index(drop=True)
            )
            cw_sub, _ = compute_class_weights(train_subset["label_id"].tolist())
 
            for mode in bert_modes:
                model_name   = f"bert_{mode}"
                frac_str     = str(fraction).replace(".", "p")
                bert_pred_path = os.path.join(
                    preds_dir, f"{model_name}_seed{seed}_frac{frac_str}_test.csv"
                )
                preds = _load_if_cached(
                    bert_pred_path, f"{model_name} seed={seed} frac={fraction}"
                )
                if preds is None:
                    preds = train_bert_model(
                        mode, train_subset, val_df, test_df,
                        model_dir=os.path.join(
                            models_dir, f"{model_name}_seed{seed}_frac{frac_str}"
                        ),
                        prediction_path=bert_pred_path,
                        seed=seed, data_fraction=fraction,
                        class_weights_tensor=cw_sub,
                    )
                all_results.append({
                    "model_name": model_name, "seed": seed,
                    "data_fraction": fraction,
                    "metrics": evaluate_predictions(preds),
                })
 
    return all_results, all_predictions
 
 
# ── 9–12. Post-processing ─────────────────────────────────────
 
def post_processing(all_results, all_predictions, test_df):
    # Aggregate results
    save_aggregated_results(all_results)
    save_ablation_category_conditioning(all_results)
    save_ablation_data_fraction(all_results)
 
    # Scoring layer (use category_pooling predictions from last seed)
    pooling_preds = [
        p for p in all_predictions
        if p["model_name"].iloc[0] == "bert_category_pooling"
    ]
    if pooling_preds:
        best_preds = pooling_preds[-1]   # last seed
        compute_and_save_scores(best_preds)
 
    # Failure analysis
    combined = pd.concat(all_predictions, ignore_index=True)
    generate_failure_cases(combined)

    # Figures
    generate_all_figures(all_results, all_predictions)
 
 
# ── Summary ──────────────────────────────────────────────────
 
def save_run_summary(all_results, data_source, seeds, data_fractions):
    summary = {
        "project":                  "mams-acsa-aspect-conditioning",
        "fast_mode":                config.FAST_MODE,
        "seeds":                    seeds,
        "data_fractions":           data_fractions,
        "lstm_skipped":             True,
        "lstm_skip_reason":         "GloVe embeddings not available",
        "data_source":              data_source,
        "models_trained":           sorted(set(r["model_name"] for r in all_results)),
        "created_at":               datetime.now().isoformat(),
    }
    path = os.path.join(config.ARTIFACTS_DIR, "logs", "run_summary.json")
    save_json(path, summary)
    log_message(f"Saved run summary → {path}")
 
    # Print artifact list
    log_message("\nGenerated artifacts:")
    for root_dir, _, files in os.walk(config.ARTIFACTS_DIR):
        for f in sorted(files):
            log_message(f"  {os.path.join(root_dir, f)}")
 
 
# ── Entry point ──────────────────────────────────────────────
 
def main():
    start_time = datetime.now()
 
    # 1. Startup
    startup()
 
    # 2. Data check
    data_source = check_data()
 
    # 3–7. Data pipeline
    filtered_df = build_data_pipeline(data_source)
 
    # Runtime mode
    seeds          = config.FAST_MODE_SEEDS          if config.FAST_MODE else config.SEEDS
    data_fractions = config.FAST_MODE_DATA_FRACTIONS if config.FAST_MODE else config.DATA_FRACTIONS
 
    # 8. Training loop
    with timer("Full training loop"):
        all_results, all_predictions = run_training_loop(
            filtered_df, seeds, data_fractions
        )
 
    # Load test_df for scoring reference
    _, _, test_df = load_split_dfs(filtered_df)
 
    # 9–12. Post-processing
    post_processing(all_results, all_predictions, test_df)
 
    # Summary
    save_run_summary(all_results, data_source, seeds, data_fractions)
 
    elapsed = (datetime.now() - start_time).total_seconds()
    log_message(f"\nPipeline complete in {elapsed:.1f}s")
 
 
if __name__ == "__main__":
    main()