# Does Aspect Conditioning Improve Review Sentiment Classification?
A Comparative Study on the MAMS-ACSA Benchmark

---

## Overview

This project investigates whether conditioning a sentiment classifier on the target aspect category improves prediction accuracy.
We train and compare five models of increasing sophistication on the **MAMS-ACSA** (Multi-Aspect Multi-Sentence Aspect-Category Sentiment Analysis) dataset, which provides dense aspect-category annotations for restaurant reviews.

The task is **Aspect-Category Sentiment Analysis (ACSA)**: given a review sentence and one of eight predefined aspect categories, predict the sentiment polarity (negative / neutral / positive).

---

## Dataset

**MAMS-ACSA** — sourced from [siat-nlp/MAMS-for-ABSA](https://github.com/siat-nlp/MAMS-for-ABSA).

| Split | Expected path |
|-------|---------------|
| Train | `data/MAMS-ACSA/raw/train.xml` |
| Validation | `data/MAMS-ACSA/raw/val.xml` |
| Test | `data/MAMS-ACSA/raw/test.xml` |

Official splits are used directly; no random re-splitting is applied.
Each sample is a (sentence, aspect\_category, sentiment) triplet.
Eight aspect categories are considered: *food, service, staff, price, ambience, menu, place, miscellaneous*.

---

## Models

| # | Name | Description |
|---|------|-------------|
| 1 | **Majority baseline** | Always predicts the most frequent training label. |
| 2 | **TF-IDF + Logistic Regression** | Unigram + bigram bag-of-words on the sentence; class-balanced LR. |
| 3 | **BERT Sentence-Only** | `bert-base-uncased` fine-tuned on the sentence alone; no aspect information. |
| 4 | **BERT Category-Concat** | Input formatted as `[CLS] category [SEP] sentence [SEP]`; aspect fed as a prefix. |
| 5 | **BERT Category-Pooling** | Extends Model 4 with a lightweight category-aware attention pooling head. The mean of category-segment token representations forms a query that attends over sentence-segment tokens via scaled dot-product attention. The weighted pooled vector is concatenated with the `[CLS]` representation and projected to three classes (Linear 1536→3). Inspired by CapsNet (Jiang et al., 2019) and AC-MIMLLN (Cai et al., 2020). |
| 6 | **GCAP-BERT** | Model 5 architecture warm-started from the Model 4 checkpoint, enabling transfer of category-conditioned representations. |

Models 3–6 share the same tokeniser (`bert-base-uncased`, fast tokeniser), optimizer (AdamW, lr=2e-5), linear warmup schedule (10% of total steps), and class-weighted cross-entropy loss. Early stopping on validation Macro-F1 with patience 2 is applied to all BERT models.

---

## How to Run

```bash
python main.py
```

No manual intervention is required. The pipeline:

1. Verifies that the MAMS-ACSA XML files are present (exits with an informative error if not).
2. Parses the XML files and saves a filtered CSV.
3. Trains all models across three random seeds (42, 43, 44).
4. Runs a data-fraction ablation at fractions 0.1, 0.5, and 1.0.
5. Aggregates results, generates all figures, runs the scoring layer, and produces a failure analysis.

**Checkpoint / resume:** If a prediction CSV for a given model and seed already exists in `artifacts/predictions/`, that model is skipped and its predictions are loaded directly. This means an interrupted run can be resumed without re-training completed models.

**Fast mode:** Set `FAST_MODE = True` in `src/config.py` to run only seed 42 and data fraction 1.0 — useful for smoke-testing the pipeline.

---

## Configuration

All hyperparameters and paths are centralised in `src/config.py`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `FAST_MODE` | `False` | Reduce seeds and data fractions for quick debugging. |
| `USE_CLASS_WEIGHTS` | `True` | Weight cross-entropy loss by inverse class frequency. |
| `USE_SENTIMENT_INIT` | `False` | Warm-start Model 5 classifier from sentiment dictionary (ablation only). |
| `BERT_EPOCHS` | `3` | Maximum training epochs for all BERT models. |
| `BERT_LR` | `2e-5` | AdamW learning rate. |
| `BATCH_SIZE` | `16` | Training and evaluation batch size. |
| `MAX_LEN` | `128` | Maximum token sequence length. |
| `SEEDS` | `[42, 43, 44]` | Seeds used in full-run mode. |
| `DATA_FRACTIONS` | `[0.1, 0.5, 1.0]` | Training data fractions for ablation. |

---

## Output Artifacts

All outputs are written under `artifacts/`.

```
artifacts/
├── tables/
│   ├── main_results_by_seed.csv          # Per-seed Macro-F1, accuracy, per-class F1
│   ├── main_results_mean_std.csv         # Mean ± std across seeds (main results table)
│   ├── per_class_f1.csv                  # Per-class breakdown
│   ├── ablation_category_conditioning.csv
│   ├── ablation_data_fraction.csv
│   ├── restaurant_aspect_scores.csv
│   ├── failure_cases_all.csv
│   └── failure_cases_selected.csv        # Template for manual qualitative analysis
├── figures/
│   ├── model_comparison_macro_f1.png     # Main results bar chart (all models, mean ± std)
│   ├── bert_variants_ablation.png        # Models 4/5/6 ablation bar chart
│   ├── confusion_matrix_{model}_seed{n}.png
│   ├── per_category_f1.png               # Per-category F1: Model 3 vs Model 6
│   ├── data_fraction_macro_f1.png        # Learning curve ablation
│   ├── restaurant_aspect_score_example.png
│   ├── label_distribution_filtered.png
│   └── category_distribution_filtered.png
├── models/
│   └── {model_name}_seed{n}/             # Saved weights and tokenizer per (model, seed)
├── predictions/
│   └── {model_name}_seed{n}_test.csv     # Test predictions per (model, seed)
└── logs/
    └── run_summary.json                  # Run metadata and artifact index
```

A local SQLite database is maintained at `data/absa.sqlite3` for structured sample storage.

---

## Project Structure

```
assignment-new-beklJoey/
├── main.py                  # Single entry point
├── src/
│   ├── config.py            # All constants and hyperparameters
│   ├── parse_mams.py        # XML → DataFrame parsing
│   ├── validate.py          # Dataset statistics and filtering
│   ├── storage.py           # SQLite persistence
│   ├── datasets.py          # PyTorch Dataset for BERT tokenisation
│   ├── features.py          # Class weight computation
│   ├── preprocess.py        # Text preprocessing utilities
│   ├── models_tfidf.py      # Models 1–2 (Majority, TF-IDF+LR)
│   ├── models_bert.py       # Models 3–5 (BERT variants)
│   ├── models_bert_v2.py    # Model 6 (GCAP-BERT)
│   ├── evaluate.py          # Metrics, aggregation, confusion matrices
│   ├── scoring.py           # Downstream restaurant aspect scoring layer
│   ├── failure_analysis.py  # Misclassification collection
│   └── visualise.py         # All report figures
├── data/
│   └── MAMS-ACSA/raw/       # Place train.xml, val.xml, test.xml here
├── environment.yml
└── requirements.txt
```

---

## Reproducibility

- Seeds: 42, 43, 44 (full mode); 42 only (fast mode).
- Official MAMS-ACSA train/val/test splits are used without modification.
- All random operations are seeded via `src/utils.set_global_seed`.
- No paid services or external APIs are used.
- All plots are saved to disk; no interactive display is required.

---

## Requirements

Install dependencies via conda:

```bash
conda env create -f environment.yml
conda activate <env_name>
```

Or via pip:

```bash
pip install -r requirements.txt
```

Key dependencies: `torch`, `transformers`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `tqdm`.
