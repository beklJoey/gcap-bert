# src/models_bert_v2.py
# Model 5: GCAP-BERT (Gated Category-Aware Pooling BERT)
#
# Architecture:
#   Input : [CLS] sentence [SEP] category [SEP]
#   1. BERT encoder → h_cls, q_cat (mean of category tokens), H_sent
#   2. Multi-head attention: pooled = MHA(query=q_cat, key=H_sent, value=H_sent)
#   3. Gated fusion:
#        gate  = sigmoid(W_g([h_cls; pooled]))
#        fused = gate * pooled + (1 - gate) * h_cls
#   4. Residual logits:
#        logits_cls  = Linear(h_cls → 3)
#        logits_pool = MLP([h_cls; pooled; fused] → 768 → 3)
#        final       = logits_cls + α * logits_pool
#        α is a learnable scalar initialised to 0.0
#
# Key design properties:
#   - When α=0 at init, Model 5 ≡ Model 3 (safe warm-start)
#   - Pooling branch only learns to *correct* the strong CLS baseline
#   - Can warm-start BERT weights from a trained category_concat checkpoint
#
# Inspired by:
#   - CapsNet aspect-aware normalisation (Jiang et al., 2019)
#   - AC-MIMLLN category-guided attention  (Cai et al., 2020)
#   - Residual/gated fusion designs in ABSA literature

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
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

try:
    from transformers import AdamW
except ImportError:
    from torch.optim import AdamW

from src import config
from src.datasets import BERTDataset, collate_fn
from src.features import compute_class_weights
from src.utils import log_message, save_dataframe


# ── Model 5: GCAP-BERT ───────────────────────────────────────

class GCAPBert(nn.Module):
    """
    Gated Category-Aware Pooling BERT (GCAP-BERT).

    Forward pass:
      1. BERT on [CLS] sentence [SEP] category [SEP]
      2. h_cls  = H[:, 0, :]
         q_cat  = mean of category token hidden states   (type==1, non-SEP)
         H_sent = sentence token hidden states            (type==0, non-CLS, non-SEP)
      3. pooled = MultiheadAttention(query=q_cat, key=H_sent, value=H_sent)
      4. gate   = sigmoid(W_g([h_cls; pooled]))
         fused  = gate * pooled + (1 - gate) * h_cls
      5. logits_cls  = Linear(h_cls → 3)
         logits_pool = MLP([h_cls; pooled; fused] → 768 → 3)
         logits       = logits_cls + α * logits_pool
         α is a learnable scalar initialised to 0.0
    """

    def __init__(
        self,
        bert_model_name: str = "bert-base-uncased",
        num_labels: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        alpha_init: float = 0.0,
    ):
        super().__init__()
        self.bert       = AutoModel.from_pretrained(bert_model_name)
        hidden          = self.bert.config.hidden_size  # 768

        # Multi-head attention for category-aware pooling
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Gated fusion
        self.gate_linear = nn.Linear(hidden * 2, hidden)

        # CLS branch classifier (mirrors Model 3 head)
        self.cls_head = nn.Linear(hidden, num_labels)

        # Pooling branch MLP: [h_cls; pooled; fused] → 768 → 3
        self.pool_mlp = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )

        # Learnable residual scale — init to 0 so Model 5 starts as Model 3
        self.alpha = nn.Parameter(torch.tensor(alpha_init))

        self.dropout = nn.Dropout(dropout)

    # ── Mask helpers ─────────────────────────────────────────

    @staticmethod
    def _sent_mask(input_ids, token_type_ids, attention_mask):
        """Bool mask: True for real sentence tokens (type==0, not CLS/SEP)."""
        sep_id = 102
        cls_id = 101
        return (
            (token_type_ids == 0) &
            (input_ids != sep_id) &
            (input_ids != cls_id)
        )

    @staticmethod
    def _cat_mask(input_ids, token_type_ids, attention_mask):
        """Bool mask: True for real category tokens (type==1, not SEP, not PAD)."""
        sep_id = 102
        return (
            (token_type_ids == 1) &
            (input_ids != sep_id) &
            (attention_mask == 1)
        )

    # ── Forward ──────────────────────────────────────────────

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        H      = outputs.last_hidden_state  # [B, seq_len, 768]
        h_cls  = H[:, 0, :]                 # [B, 768]
        B      = H.size(0)

        pooled_list = []

        for i in range(B):
            ids   = input_ids[i]
            tt    = token_type_ids[i]
            attn  = attention_mask[i]
            h     = H[i]                    # [seq_len, 768]

            sent_m = self._sent_mask(ids, tt, attn)   # bool [seq_len]
            cat_m  = self._cat_mask(ids, tt, attn)    # bool [seq_len]

            # Fallback to h_cls if either mask is empty
            if sent_m.sum() == 0 or cat_m.sum() == 0:
                pooled_list.append(h_cls[i])
                continue

            H_sent  = h[sent_m].unsqueeze(0)           # [1, n_sent, 768]
            q_cat   = h[cat_m].mean(dim=0, keepdim=True).unsqueeze(0)  # [1, 1, 768]

            # Multi-head attention: category as query, sentence as key/value
            attn_out, _ = self.mha(
                query=q_cat,
                key=H_sent,
                value=H_sent,
            )  # [1, 1, 768]
            pooled_list.append(attn_out.squeeze(0).squeeze(0))  # [768]

        pooled = torch.stack(pooled_list, dim=0)   # [B, 768]

        # Gated fusion
        gate  = torch.sigmoid(self.gate_linear(
            torch.cat([h_cls, pooled], dim=-1)
        ))                                          # [B, 768]
        fused = gate * pooled + (1 - gate) * h_cls  # [B, 768]

        # Residual logits
        logits_cls  = self.cls_head(self.dropout(h_cls))                          # [B, 3]
        logits_pool = self.pool_mlp(
            self.dropout(torch.cat([h_cls, pooled, fused], dim=-1))
        )                                                                           # [B, 3]
        logits = logits_cls + self.alpha * logits_pool                             # [B, 3]

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return _Output(loss=loss, logits=logits)


class _Output:
    def __init__(self, loss, logits):
        self.loss   = loss
        self.logits = logits


# ── Evaluation helper ────────────────────────────────────────

def _evaluate(model, data_loader, device):
    model.eval()
    all_preds, all_labels, all_ids, all_confs = [], [], [], []
    with torch.no_grad():
        for batch in data_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)

            out    = model(input_ids, attention_mask, token_type_ids)
            probs  = F.softmax(out.logits, dim=1)
            preds  = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_ids.extend(batch["sample_ids"])
            all_confs.extend(probs.max(dim=1).values.cpu().tolist())
    return all_labels, all_preds, all_ids, all_confs


# ── Public training entry point ──────────────────────────────

def train_gcap_bert(
    train_df,
    val_df,
    test_df,
    model_dir,
    prediction_path,
    seed,
    data_fraction,
    class_weights_tensor=None,
    warmstart_checkpoint=None,
):
    """
    Train GCAP-BERT (Model 5) and evaluate on the test set.

    Args:
        train_df              : training DataFrame
        val_df                : validation DataFrame
        test_df               : test DataFrame
        model_dir             : directory to save model weights
        prediction_path       : CSV path for test predictions
        seed                  : random seed
        data_fraction         : fraction of training data used
        class_weights_tensor  : optional pre-computed class weights
        warmstart_checkpoint  : optional path to a category_concat model dir
                                (loads BERT weights only, not the classifier)

    Returns:
        predictions_df : DataFrame with columns
            sample_id, sentence, aspect_category,
            gold_label, pred_label, confidence
    """
    os.makedirs(model_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)

    # category_pooling tokenisation = sentence first, category second
    train_ds = BERTDataset(train_df, tokenizer, mode="category_concat", max_len=config.MAX_LEN)
    val_ds   = BERTDataset(val_df,   tokenizer, mode="category_concat", max_len=config.MAX_LEN)
    test_ds  = BERTDataset(test_df,  tokenizer, mode="category_concat", max_len=config.MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = GCAPBert(bert_model_name="bert-base-uncased", num_labels=3).to(device)

    # Warm-start BERT weights from category_concat checkpoint (optional)
    if warmstart_checkpoint and os.path.isdir(warmstart_checkpoint):
        try:
            warm_bert = AutoModel.from_pretrained(warmstart_checkpoint)
            model.bert.load_state_dict(warm_bert.state_dict())
            log_message(f"[GCAP-BERT] Warm-started BERT from {warmstart_checkpoint}")
        except Exception as e:
            log_message(f"[GCAP-BERT] Warm-start failed ({e}), training from scratch.")

    # Class-weighted loss
    if class_weights_tensor is None:
        class_weights_tensor, _ = compute_class_weights(train_df["label_id"].tolist())
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))

    optimizer    = AdamW(model.parameters(), lr=config.BERT_LR, weight_decay=0.01)
    total_steps  = max(1, len(train_loader) * config.BERT_EPOCHS)
    warmup_steps = int(total_steps * config.BERT_WARMUP_RATIO)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_macro = -1.0
    best_state = None
    no_improve = 0
    patience   = 2

    for epoch in range(config.BERT_EPOCHS):
        model.train()
        print(f"\n[GCAP-BERT] Epoch {epoch+1}/{config.BERT_EPOCHS}")

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)

            out  = model(input_ids, attention_mask, token_type_ids)
            loss = criterion(out.logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

        val_labels, val_preds, _, _ = _evaluate(model, val_loader, device)
        macro_f1 = f1_score(val_labels, val_preds, average="macro", zero_division=0)
        log_message(
            f"GCAP-BERT seed={seed} epoch={epoch+1} "
            f"val_macro_f1={macro_f1:.4f} alpha={model.alpha.item():.4f}"
        )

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
    torch.save(model.state_dict(), os.path.join(model_dir, "gcap_bert.pt"))
    tokenizer.save_pretrained(model_dir)
    log_message(f"Saved GCAP-BERT → {model_dir}")

    # Test evaluation
    gold_labels, pred_labels, sample_ids, confidences = _evaluate(model, test_loader, device)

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
        log_message(f"Saved GCAP-BERT predictions → {prediction_path}")

    return predictions_df