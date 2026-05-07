# src/models_bert_v2.py
# Model 5: GCAP-BERT v2 (Gated Category-Aware Pooling BERT)
#
# Optimisations over v1:
#   1. Margin loss (inspired by CapsNet, Jiang et al. 2019)
#   2. Layer-wise learning rates: BERT=1e-5, heads=5e-5, alpha=1e-3
#   3. Sentiment-guided cls_head init (optional, USE_SENTIMENT_INIT)

import json
import os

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


# ── Margin Loss ──────────────────────────────────────────────

def margin_loss(logits, labels, num_classes=3, m_plus=0.9, m_minus=0.1, lambda_=0.5):
    """
    Margin loss inspired by CapsNet (Jiang et al., 2019).
    Penalises both: correct class below m_plus AND wrong class above m_minus.
    More discriminative than cross-entropy for multi-sentiment MAMS sentences.
    """
    probs   = torch.sigmoid(logits)
    one_hot = F.one_hot(labels, num_classes).float()
    loss = (
        one_hot * F.relu(m_plus - probs) ** 2 +
        lambda_ * (1 - one_hot) * F.relu(probs - m_minus) ** 2
    )
    return loss.sum(dim=1).mean()


# ── Model 5: GCAP-BERT ───────────────────────────────────────

class GCAPBert(nn.Module):
    def __init__(
        self,
        bert_model_name="bert-base-uncased",
        num_labels=3,
        num_heads=8,
        dropout=0.1,
        alpha_init=0.1,
    ):
        super().__init__()
        self.bert    = AutoModel.from_pretrained(bert_model_name)
        hidden       = self.bert.config.hidden_size  # 768
        self.hidden  = hidden
        self.num_labels = num_labels

        self.mha = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.gate_linear = nn.Linear(hidden * 2, hidden)
        self.cls_head    = nn.Linear(hidden, num_labels)
        self.pool_mlp    = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_labels),
        )
        self.alpha   = nn.Parameter(torch.tensor(alpha_init))
        self.dropout = nn.Dropout(dropout)

    def load_sentiment(self, tokenizer, sentiment_dict_path):
        """Warm-start cls_head from sentiment word BERT embeddings."""
        if not os.path.exists(sentiment_dict_path):
            log_message(f"[GCAP-BERT] {sentiment_dict_path} not found — skipping sentiment init.")
            return
        with open(sentiment_dict_path, "r", encoding="utf-8") as f:
            sd = json.load(f)
        device = next(self.bert.parameters()).device
        self.bert.eval()
        label_order = ["negative", "neutral", "positive"]
        sentiment_vecs = []
        with torch.no_grad():
            for polarity in label_order:
                words = sd.get(polarity, [])[:30]
                if not words:
                    sentiment_vecs.append(None)
                    continue
                vecs = []
                for word in words:
                    enc = tokenizer(word, return_tensors="pt",
                                    truncation=True, max_length=8, padding=False)
                    enc = {k: v.to(device) for k, v in enc.items()}
                    out = self.bert(**enc)
                    vecs.append(out.last_hidden_state[:, 0, :].squeeze(0))
                sentiment_vecs.append(torch.stack(vecs).mean(dim=0))
        with torch.no_grad():
            for label_id, vec in enumerate(sentiment_vecs):
                if vec is not None:
                    self.cls_head.weight.data[label_id] = vec.to(device)
        log_message(f"[GCAP-BERT] Sentiment init applied from {sentiment_dict_path}")
        self.bert.train()

    @staticmethod
    def _sent_mask(input_ids, token_type_ids, attention_mask):
        return (token_type_ids == 0) & (input_ids != 102) & (input_ids != 101)

    @staticmethod
    def _cat_mask(input_ids, token_type_ids, attention_mask):
        return (token_type_ids == 1) & (input_ids != 102) & (attention_mask == 1)

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        H     = outputs.last_hidden_state
        h_cls = H[:, 0, :]
        B     = H.size(0)

        pooled_list = []
        for i in range(B):
            ids  = input_ids[i]
            tt   = token_type_ids[i]
            attn = attention_mask[i]
            h    = H[i]
            sent_m = self._sent_mask(ids, tt, attn)
            cat_m  = self._cat_mask(ids, tt, attn)
            if sent_m.sum() == 0 or cat_m.sum() == 0:
                pooled_list.append(h_cls[i])
                continue
            H_sent = h[sent_m].unsqueeze(0)
            q_cat  = h[cat_m].mean(dim=0, keepdim=True).unsqueeze(0)
            attn_out, _ = self.mha(query=q_cat, key=H_sent, value=H_sent)
            pooled_list.append(attn_out.squeeze(0).squeeze(0))

        pooled = torch.stack(pooled_list, dim=0)
        gate   = torch.sigmoid(self.gate_linear(torch.cat([h_cls, pooled], dim=-1)))
        fused  = gate * pooled + (1 - gate) * h_cls

        logits_cls  = self.cls_head(self.dropout(h_cls))
        logits_pool = self.pool_mlp(self.dropout(torch.cat([h_cls, pooled, fused], dim=-1)))
        logits      = logits_cls + self.alpha * logits_pool

        loss = None
        if labels is not None:
            main_loss = margin_loss(logits, labels, num_classes=self.num_labels)
            # Auxiliary loss: force pool_mlp to independently learn sentiment
            # Inspired by multi-task learning in AC-MIMLLN (Cai et al., 2020)
            aux_loss  = margin_loss(logits_pool, labels, num_classes=self.num_labels)
            loss = main_loss + 0.3 * aux_loss

        return _Output(loss=loss, logits=logits)


class _Output:
    def __init__(self, loss, logits):
        self.loss   = loss
        self.logits = logits


# ── Evaluation ───────────────────────────────────────────────

def _evaluate(model, data_loader, device):
    model.eval()
    all_preds, all_labels, all_ids, all_confs = [], [], [], []
    with torch.no_grad():
        for batch in data_loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels         = batch["labels"].to(device)
            out   = model(input_ids, attention_mask, token_type_ids)
            probs = F.softmax(out.logits, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_ids.extend(batch["sample_ids"])
            all_confs.extend(probs.max(dim=1).values.cpu().tolist())
    return all_labels, all_preds, all_ids, all_confs


# ── Training entry point ─────────────────────────────────────

def train_gcap_bert(
    train_df, val_df, test_df,
    model_dir, prediction_path,
    seed, data_fraction,
    class_weights_tensor=None,
    warmstart_checkpoint=None,
):
    os.makedirs(model_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=True)

    train_ds = BERTDataset(train_df, tokenizer, mode="category_concat", max_len=config.MAX_LEN)
    val_ds   = BERTDataset(val_df,   tokenizer, mode="category_concat", max_len=config.MAX_LEN)
    test_ds  = BERTDataset(test_df,  tokenizer, mode="category_concat", max_len=config.MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = GCAPBert(bert_model_name="bert-base-uncased", num_labels=3).to(device)

    # Warm-start BERT from category_concat checkpoint
    if warmstart_checkpoint and os.path.isdir(warmstart_checkpoint):
        try:
            warm_bert = AutoModel.from_pretrained(warmstart_checkpoint)
            model.bert.load_state_dict(warm_bert.state_dict())
            log_message(f"[GCAP-BERT] Warm-started BERT from {warmstart_checkpoint}")
        except Exception as e:
            log_message(f"[GCAP-BERT] Warm-start failed ({e}), training from scratch.")

    # Sentiment-guided cls_head init (optional)
    if getattr(config, "USE_SENTIMENT_INIT", False):
        model.load_sentiment(tokenizer, config.SENTIMENT_DICT_PATH)

    # ── Layer-wise learning rates ─────────────────────────────
    optimizer = AdamW([
        {"params": model.bert.parameters(),        "lr": 1e-5,  "weight_decay": 0.01},
        {"params": model.mha.parameters(),         "lr": 5e-5,  "weight_decay": 0.01},
        {"params": model.gate_linear.parameters(), "lr": 5e-5,  "weight_decay": 0.01},
        {"params": model.cls_head.parameters(),    "lr": 5e-5,  "weight_decay": 0.01},
        {"params": model.pool_mlp.parameters(),    "lr": 5e-5,  "weight_decay": 0.01},
        {"params": [model.alpha],                  "lr": 1e-3,  "weight_decay": 0.0},
    ])

    total_steps  = max(1, len(train_loader) * config.BERT_EPOCHS)
    warmup_steps = int(total_steps * config.BERT_WARMUP_RATIO)
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps,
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
            out  = model(input_ids, attention_mask, token_type_ids, labels=labels)
            out.loss.backward()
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

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    torch.save(model.state_dict(), os.path.join(model_dir, "gcap_bert.pt"))
    tokenizer.save_pretrained(model_dir)
    log_message(f"Saved GCAP-BERT → {model_dir}")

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