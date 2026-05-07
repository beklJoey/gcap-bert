# src/parse_mams.py
# Parses MAMS-ACSA XML files into a unified DataFrame.
#
# MAMS-ACSA XML structure:
# <sentences>
#   <sentence id="...">
#     <text>...</text>
#     <aspectCategories>
#       <aspectCategory category="food" polarity="positive"/>
#       <aspectCategory category="service" polarity="negative"/>
#     </aspectCategories>
#   </sentence>
# </sentences>

import xml.etree.ElementTree as ET

import pandas as pd

from src import config
from src.utils import log_message, save_dataframe


def _parse_xml_file(path, split_name):
    """Parse a single MAMS-ACSA XML file into a list of row dicts."""
    tree = ET.parse(path)
    root = tree.getroot()
    rows = []

    for sentence_node in root.findall(".//sentence"):
        sentence_id = sentence_node.attrib.get("id", "").strip()
        sentence_text = sentence_node.findtext("text", "").strip()

        if not sentence_text:
            continue

        category_nodes = sentence_node.findall("aspectCategories/aspectCategory")
        for cat_index, cat_node in enumerate(category_nodes):
            category = cat_node.attrib.get("category", "").strip().lower()
            polarity = cat_node.attrib.get("polarity", "").strip().lower()

            # Skip unknown categories or polarities
            if category not in config.ASPECT_CATEGORIES:
                continue
            if polarity not in config.LABELS:
                continue

            label_id = config.LABELS[polarity]
            sample_id = f"{split_name}_{sentence_id}_{cat_index}"

            rows.append(
                {
                    "sample_id":       sample_id,
                    "sentence_id":     sentence_id,
                    "original_split":  split_name,
                    "sentence":        sentence_text,
                    "aspect_category": category,
                    "polarity":        polarity,
                    "label_id":        label_id,
                }
            )

    return rows


def parse_and_save():
    """
    Parse all three MAMS-ACSA splits (train / val / test) and save:
      - data/processed/mams_acsa_raw.csv  (all rows combined)

    Returns the combined DataFrame.
    """
    all_rows = []

    split_map = {
        "train": config.MAMS_TRAIN_PATH,
        "val":   config.MAMS_VAL_PATH,
        "test":  config.MAMS_TEST_PATH,
    }

    for split_name, path in split_map.items():
        rows = _parse_xml_file(path, split_name)
        log_message(f"Parsed {len(rows)} samples from {split_name} split ({path}).")
        all_rows.extend(rows)

    if not all_rows:
        raise ValueError("No labelled aspect-category rows found in MAMS-ACSA XML files.")

    df = pd.DataFrame(all_rows)
    save_dataframe(df, config.PROCESSED_RAW_PATH)
    log_message(f"Saved {len(df)} total rows to {config.PROCESSED_RAW_PATH}.")
    return df


def load_split_dfs(filtered_df):
    """
    Split the filtered DataFrame back into train / val / test
    using the original_split column (which reflects MAMS official splits).

    Returns: train_df, val_df, test_df
    """
    train_df = filtered_df[filtered_df["original_split"] == "train"].copy().reset_index(drop=True)
    val_df   = filtered_df[filtered_df["original_split"] == "val"].copy().reset_index(drop=True)
    test_df  = filtered_df[filtered_df["original_split"] == "test"].copy().reset_index(drop=True)
    return train_df, val_df, test_df