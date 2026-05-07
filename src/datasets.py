# src/datasets.py
# PyTorch Dataset classes for all BERT models.
#
# Tokenization order follows the MAMS reference implementation:
#   sentence_only   : [CLS] sentence [SEP]
#   category_concat : [CLS] sentence [SEP] category [SEP]
#   category_pooling: [CLS] sentence [SEP] category [SEP]   (same as above)
#
# token_type_ids:
#   sentence tokens → 0   (text_a)
#   category tokens → 1   (text_b)
#
# This means in Model 4:
#   query  = category tokens  (token_type_ids == 1, excluding [SEP])
#   keys   = sentence tokens  (token_type_ids == 0, excluding [CLS] and [SEP])

import torch
from torch.utils.data import Dataset


class BERTDataset(Dataset):
    """
    Supports three BERT input modes:
      - "sentence_only"    : [CLS] sentence [SEP]
      - "category_concat"  : [CLS] sentence [SEP] category [SEP]
      - "category_pooling" : [CLS] sentence [SEP] category [SEP]
                             (identical tokenisation to category_concat;
                              custom pooling is handled inside the model)
    """

    def __init__(self, df, tokenizer, mode="sentence_only", max_len=128):
        self.df        = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.mode      = mode
        self.max_len   = max_len

        assert mode in ("sentence_only", "category_concat", "category_pooling"), \
            f"Unknown mode: {mode}"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row       = self.df.iloc[idx]
        sentence  = str(row["sentence"])
        category  = str(row["aspect_category"])
        label     = int(row["label_id"])
        sample_id = str(row["sample_id"])

        if self.mode == "sentence_only":
            encoding = self.tokenizer(
                sentence,
                truncation=True,
                max_length=self.max_len,
                padding="max_length",
                return_tensors="pt",
            )
        else:
            # category_concat and category_pooling:
            # tokenizer(text_a, text_b) produces:
            #   [CLS] sentence [SEP] category [SEP]
            #   token_type_ids: 0...0  1...1
            encoding = self.tokenizer(
                sentence,   # text_a → token_type_ids = 0
                category,   # text_b → token_type_ids = 1
                truncation=True,
                max_length=self.max_len,
                padding="max_length",
                return_tensors="pt",
            )

        return {
            "input_ids":      encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "token_type_ids": encoding["token_type_ids"].squeeze(0),
            "labels":         torch.tensor(label, dtype=torch.long),
            "sample_ids":     sample_id,
        }


def collate_fn(batch):
    """
    Collate a list of BERTDataset items into a batch dict.
    sample_ids kept as plain list (not a tensor).
    """
    return {
        "input_ids":      torch.stack([item["input_ids"]      for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "token_type_ids": torch.stack([item["token_type_ids"] for item in batch]),
        "labels":         torch.stack([item["labels"]         for item in batch]),
        "sample_ids":     [item["sample_ids"] for item in batch],
    }