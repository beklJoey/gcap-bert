# src/failure_analysis.py
# Collects all misclassified test cases and generates a CSV template
# for manual error analysis (to be filled and cited in the report).

import os

import pandas as pd

from src import config
from src.utils import log_message, save_dataframe


def generate_failure_cases(all_predictions_df, output_dir=None):
    """
    Collect all misclassified cases across all models and seeds.

    Args:
        all_predictions_df : concatenated predictions DataFrame with extra
                             columns: model_name, seed
        output_dir         : defaults to artifacts/tables/

    Saves:
        failure_cases_all.csv      — all errors
        failure_cases_selected.csv — 10-row template (if not already filled)
    """
    if output_dir is None:
        output_dir = os.path.join(config.ARTIFACTS_DIR, "tables")
    os.makedirs(output_dir, exist_ok=True)

    # All failures
    failures = all_predictions_df[
        all_predictions_df["gold_label"] != all_predictions_df["pred_label"]
    ].copy()

    id_to_label = config.ID_TO_LABEL
    failures["gold_label_name"] = failures["gold_label"].map(id_to_label)
    failures["pred_label_name"] = failures["pred_label"].map(id_to_label)

    all_path = os.path.join(output_dir, "failure_cases_all.csv")
    save_dataframe(failures, all_path)
    log_message(f"Saved {len(failures)} failure cases → {all_path}")

    # Selected template (only create if not already manually filled)
    selected_path = os.path.join(output_dir, "failure_cases_selected.csv")
    if not os.path.exists(selected_path):
        # Pick 10 diverse examples: prefer cases where bert_category_pooling fails
        # Fall back to any failures if not enough pooling failures exist
        pooling_fails = failures[failures.get("model_name", pd.Series()) == "bert_category_pooling"] \
            if "model_name" in failures.columns else pd.DataFrame()

        if len(pooling_fails) >= 10:
            template = pooling_fails.sample(10, random_state=42)
        else:
            template = failures.sample(min(10, len(failures)), random_state=42)

        template = template.copy()
        template["error_type"]   = ""   # to be filled manually
        template["explanation"]  = ""   # to be filled manually
        save_dataframe(template, selected_path)
        log_message(
            f"Template saved → {selected_path}\n"
            "  Fill 'error_type' and 'explanation' columns before submission.\n"
            "  Suggested error types: mixed_sentiment | implicit_aspect | "
            "neutral_ambiguity | multiple_aspects | sarcasm | domain_specific"
        )
    else:
        log_message(f"Skipping template generation — {selected_path} already exists.")

    return failures