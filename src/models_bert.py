# src/models_bert.py
# Four models for MAMS-ACSA aspect category sentiment classification:
#
#   Mode "sentence_only"   → BERTSentenceOnly
#   Mode "category_concat" → BERTCategoryConcat
#   Mode "category_pooling"→ BERTCategoryAwarePooling   (Model 4)
#
# Model 4 design:
#   Input : [CLS] category [SEP] sentence [SEP]
#   Query : mean of all category segment tokens (excluding special tokens)
#   Keys/Values : sentence segment tokens only (excluding [CLS],[SEP],[PAD])
#   Pooling: scaled dot-product → softmax → weighted sum
#   Final rep: concat([CLS], category-aware pooled) → Linear(1536, 3)
#
# Inspired by:
#   - CapsNet aspect-aware normalisation (Jiang et al., 2019)
#   - AC-MIMLLN category-guided attention  (Cai et al., 2020)

import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

try:
    from transformers import AdamW
except ImportError:
    from torch.optim import AdamW

from tqdm import tqdm

from src import config
from src.datasets import BERTDataset, collate_fn
from src.features import compute_class_weights
from src.utils import log_message, save_dataframe


# ── Model 4: Category-Aware Pooling ─────────────────────────

class BERTCategoryAwarePooling(nn.Module):
    """
    BERT encoder + lightweight category-aware attention pooling.

    Forward pass:
      1. Run BERT on [CLS] category [SEP] sentence [SEP] input.
      2. Identify category token positions via token_type_ids == 0
         (excluding [CLS] and first [SEP]).
      3. Identify sentence token positions via token_type_ids == 1
         (excluding final [SEP] and [PAD]).
      4. Query  = mean of category token representations.
      5. Weights = softmax(scaled dot-product(query, sentence tokens)).
      6. Pooled  = weighted sum of sentence token representations.
      7. Final   = concat([CLS] rep, pooled) → Dropout → Linear(1536, 3).
    """

    def __init__(self, bert_model_name="bert-base-uncased", num_labels=3, dropout=0.1):
        super().__init__()
        self.bert      = AutoModel.from_pretrained(bert_model_name)
        hidden_size    = self.bert.config.hidden_size          # 768
        self.dropout   = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)  # 1536 → 3

    def load_sentiment(self, tokenizer, sentiment_dict_path):
        """
        Sentiment-guided classifier initialisation.
        Inspired by CapsNet (Jiang et al., 2019) capsule-guided routing.

        Computes mean BERT [CLS] embeddings of sentiment-indicative words
        (from sentiment_dict.json) and uses them to warm-start the second
        half of the classifier weight matrix (the category-aware pooled half).

        Args:
            tokenizer           : HuggingFace tokenizer (already loaded)
            sentiment_dict_path : path to sentiment_dict.json
        """
        import json

        if not os.path.exists(sentiment_dict_path):
            log_message(f"[Model4] {sentiment_dict_path} not found — skipping sentiment init.")
            return

        with open(sentiment_dict_path, "r", encoding="utf-8") as f:
            sd = json.load(f)

        device = next(self.bert.parameters()).device
        self.bert.eval()

        # label_id: 0=negative, 1=neutral, 2=positive
        label_order = ["negative", "neutral", "positive"]

        sentiment_vecs = []
        with torch.no_grad():
            for polarity in label_order:
                words = sd.get(polarity, [])[:30]  # top-30 words for speed
                if not words:
                    sentiment_vecs.append(None)
                    continue
                vecs = []
                for word in words:
                    enc = tokenizer(
                        word, return_tensors="pt",
                        truncation=True, max_length=8, padding=False
                    )
                    enc = {k: v.to(device) for k, v in enc.items()}
                    out = self.bert(**enc)
                    cls_vec = out.last_hidden_state[:, 0, :].squeeze(0)  # [768]
                    vecs.append(cls_vec)
                sentiment_vecs.append(torch.stack(vecs).mean(dim=0))  # [768]

        # Initialise second 768 dims of classifier weight (category-aware half)
        # classifier shape: [3, 1536]
        with torch.no_grad():
            for label_id, vec in enumerate(sentiment_vecs):
                if vec is not None:
                    self.classifier.weight.data[label_id, 768:] = vec.to(device)

        log_message(f"[Model4] Sentiment-guided init applied from {sentiment_dict_path}.")
        self.bert.train()


    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        hidden = outputs.last_hidden_state  # [B, seq_len, 768]
        cls_rep = hidden[:, 0, :]           # [B, 768]

        batch_size = input_ids.size(0)
        pooled_list = []

        for i in range(batch_size):
            ids    = input_ids[i]       # [seq_len]
            tt_ids = token_type_ids[i]  # [seq_len]  0=sentence, 1=category
            attn   = attention_mask[i]  # [seq_len]
            h      = hidden[i]          # [seq_len, 768]

            # Input layout: [CLS] sentence [SEP] category [SEP]
            # token_type_ids: 0...0  1...1
            sep_id = 102
            cls_id = 101

            # Sentence token mask: type==0, exclude [CLS] and [SEP]
            sent_mask = (
                (tt_ids == 0) &
                (ids != sep_id) &
                (ids != cls_id)
            )  # [seq_len] bool

            # Category token mask: type==1, exclude [SEP] and [PAD]
            cat_mask = (
                (tt_ids == 1) &
                (ids != sep_id) &
                (attn == 1)
            )  # [seq_len] bool

            # Fallback: if masks are empty (very short inputs), use [CLS]
            if cat_mask.sum() == 0 or sent_mask.sum() == 0:
                pooled_list.append(cls_rep[i])
                continue

            cat_tokens  = h[cat_mask]   # [n_cat, 768]
            sent_tokens = h[sent_mask]  # [n_sent, 768]

            # ── Query: mean of category tokens ───────────────
            query = cat_tokens.mean(dim=0, keepdim=True)  # [1, 768]

            # ── Scaled dot-product attention ─────────────────
            scale   = h.size(-1) ** 0.5
            scores  = torch.matmul(sent_tokens, query.T) / scale  # [n_sent, 1]
            weights = F.softmax(scores, dim=0)                     # [n_sent, 1]

            # ── Category-aware pooled representation ─────────
            pooled = (sent_tokens * weights).sum(dim=0)  # [768]
            pooled_list.append(pooled)

        pooled_rep = torch.stack(pooled_list, dim=0)   # [B, 768]

        # ── Concat global + local representations ────────────
        combined = torch.cat([cls_rep, pooled_rep], dim=1)  # [B, 1536]
        combined = self.dropout(combined)
        logits   = self.classifier(combined)                 # [B, 3]

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        # Return an object with .logits for API consistency
        return _ModelOutput(loss=loss, logits=logits)


class _ModelOutput:
    """Minimal container to match HuggingFace output interface."""
    def __init__(self, loss, logits):
        self.loss   = loss
        self.logits = logits


# ── Shared training utilities ────────────────────────────────

def _build_model(mode, device, tokenizer=None, sentiment_dict_path=None):
    """Instantiate the correct model for the given mode."""
    if mode in ("sentence_only", "category_concat"):
        model = AutoModelForSequenceClassification.from_pretrained(
            "bert-base-uncased", num_labels=3
        )
    elif mode == "category_pooling":
        model = BERTCategoryAwarePooling(
            bert_model_name="bert-base-uncased", num_labels=3
        )
        if config.USE_SENTIMENT_INIT and tokenizer is not None and sentiment_dict_path is not None:
            model.load_sentiment(tokenizer, sentiment_dict_path)
    else:
        raise ValueError(f"Unknown BERT mode: {mode}")
    return model.to(device)


def _evaluate(model, data_loader, device, criterion=None):
    model.eval()
    all_preds, all_labels, all_ids, all_confs = [], [], [], []

    with torch.no_grad():
        for batch in data_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            logits = outputs.logits
            probs  = F.softmax(logits, dim=1)
            preds  = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_ids.extend(batch["sample_ids"])
            all_confs.extend(probs.max(dim=1).values.cpu().tolist())

    return all_labels, all_preds, all_ids, all_confs


# ── Public training entry point ──────────────────────────────

def train_bert_model(mode, train_df, val_df, test_df,
                     model_dir, prediction_path, seed, data_fraction,
                     class_weights_tensor=None):
    """
    Train a BERT model in the given mode and evaluate on test set.

    Args:
        mode             : "sentence_only" | "category_concat" | "category_pooling"
        train_df         : training DataFrame
        val_df           : validation DataFrame
        test_df          : test DataFrame
        model_dir        : directory to save model weights
        prediction_path  : CSV path for test predictions
        seed             : random seed (for logging)
        data_fraction    : fraction of training data used (for logging)
        class_weights_tensor : optional pre-computed weights tensor

    Returns:
        predictions_df : DataFrame with columns
            sample_id, sentence, aspect_category,
            gold_label, pred_label, confidence
    """
    os.makedirs(model_dir, exist_ok=True)

    # Dataset mode: category_pooling uses same tokenisation as category_concat
    dataset_mode = "category_concat" if mode == "category_pooling" else mode

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)

    train_ds = BERTDataset(train_df, tokenizer, mode=dataset_mode, max_len=config.MAX_LEN)
    val_ds   = BERTDataset(val_df,   tokenizer, mode=dataset_mode, max_len=config.MAX_LEN)
    test_ds  = BERTDataset(test_df,  tokenizer, mode=dataset_mode, max_len=config.MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = _build_model(mode, device, tokenizer=tokenizer, sentiment_dict_path=config.SENTIMENT_DICT_PATH)

    # Class-weighted loss
    if class_weights_tensor is None:
        class_weights_tensor, _ = compute_class_weights(train_df["label_id"].tolist())
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))

    optimizer     = AdamW(model.parameters(), lr=config.BERT_LR)
    total_steps   = max(1, len(train_loader) * config.BERT_EPOCHS)
    warmup_steps  = int(total_steps * config.BERT_WARMUP_RATIO)
    scheduler     = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_macro  = -1.0
    best_state  = None
    no_improve  = 0
    patience    = 2

    for epoch in range(config.BERT_EPOCHS):
        print(f"\n[BERT {mode}] Epoch {epoch+1}/{config.BERT_EPOCHS}")
        model.train()
        running_loss = 0.0
        batch_bar = tqdm(train_loader, desc=f"  Training", leave=False, unit="batch")
        for batch in batch_bar:
            optimizer.zero_grad()
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            loss = criterion(outputs.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            batch_bar.set_postfix(loss=f"{loss.item():.4f}")

        val_labels, val_preds, _, _ = _evaluate(model, val_loader, device)
        macro_f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)
        log_message(f"BERT [{mode}] seed={seed} epoch={epoch+1} val_macro_f1={macro_f1:.4f}")

        if macro_f1 > best_macro:
            best_macro = macro_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                log_message(f"Early stopping at epoch {epoch+1}.")
                break

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Save model
    if mode in ("sentence_only", "category_concat"):
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)
    else:
        # BERTCategoryAwarePooling: save state dict + tokenizer
        torch.save(model.state_dict(), os.path.join(model_dir, "model.pt"))
        tokenizer.save_pretrained(model_dir)

    # Test evaluation
    gold_labels, pred_labels, sample_ids, confidences = _evaluate(model, test_loader, device)

    # Build predictions DataFrame
    id_to_row = {row["sample_id"]: row for _, row in test_df.iterrows()}
    records = []
    for sid, gold, pred, conf in zip(sample_ids, gold_labels, pred_labels, confidences):
        row = id_to_row.get(sid, {})
        records.append({
            "sample_id":       sid,
            "sentence":        row.get("sentence", ""),
            "aspect_category": row.get("aspect_category", ""),
            "gold_label":      int(gold),
            "pred_label":      int(pred),
            "confidence":      float(conf),
        })

    predictions_df = pd.DataFrame(records)

    if prediction_path is not None:
        os.makedirs(os.path.dirname(prediction_path), exist_ok=True)
        save_dataframe(predictions_df, prediction_path)
        log_message(f"Saved predictions → {prediction_path}")

    return predictions_df