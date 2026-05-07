# Does Aspect Conditioning Improve Review Sentiment Classification?
A Comparative Study on Laptop and Restaurant Reviews.

## Task definition
Aspect-Based Sentiment Analysis using SemEval 2014 Task 4 ABSA. Given a review sentence and an aspect term, predict the aspect-level sentiment polarity: negative / neutral / positive.

## Dataset
Expected labelled training XML files:
- `data/raw/semeval/laptop_train.xml`
- `data/raw/semeval/restaurant_train.xml`

This project does not use the downloaded SemEval PhaseA/PhaseB test XML files because those test files do not contain gold polarity labels.

The pipeline uses only the labelled SemEval training XML files and creates deterministic 80/10/10 train/validation/test splits from all labelled rows.

Aspect terms are taken directly from SemEval annotations; they are not manually defined.

## How to run

```bash
python main.py
```

## Notes
- If `data/processed/absa_samples_filtered.csv` exists, the pipeline can use the processed fallback.
- GloVe is optional. If `data/raw/glove/glove.6B.100d.txt` is missing, the LSTM baseline is skipped.
- The repository uses deterministic seeds and internal held-out splits for reproducibility.

## Expected artifacts
- `artifacts/tables/`
- `artifacts/figures/`
- `artifacts/models/`
- `artifacts/predictions/`
- `artifacts/logs/run_summary.json`

## Reproducibility
- Seeds: 42, 43, 44
- Fixed internal split strategy: stratified 80/10/10
- No official SemEval test labels used for model selection or early stopping
- Aspect conditioning is evaluated by comparing BERT review-only and BERT aspect-concat models

## FAST_MODE
`FAST_MODE=False` is the default. Final submission should use the full experiment configuration.


- No paid services.
- Use only free/public datasets and infrastructure.
- No external database services.
  - Spawn a local database if needed.
  - If remote, it must remain accessible for 2 months after submission.
- Plain Python only.
- No notebooks.
- No Makefiles.
- Deterministic execution (fixed seeds).
- No interactive input.
- All plots saved to disk.
- Training must be feasible on limited compute.

### AI Usage Disclosure

This assignment follows UCL Category 2 GenAI usage.

- Undeclared GenAI use will be penalised.
- Reports and code not using GenAI are rewarded.
- If used, clearly disclose usage in the report.

---

## 5. Deliverables

### Report (80%)

- Max 8 pages (excluding references + optional appendix).
- Must use TMLR template (provided on Moodle).
- Must be submitted in PDF format.
- File naming format:

  Report_NLP_25-26_SNXXXXXXXX.pdf

- Include:
  - Student number
  - GitHub repo URL
- Do NOT include your name.

### Code (20%)

The repository must:

- Produce all experimental evidence presented in the report.
- Contain a single entry point: `main.py` located in the root directory.
- Execute the complete experimental workflow automatically when running:

  ```bash
  python main.py

- Include `environment.yml` in root.
- Be fully reproducible.
- Require no manual intervention.

Autograding will:

1. Install `environment.yml`
2. Run `python main.py`

Any manual README instructions will be ignored.

---

## 6. Marking Scheme

### REPORT — 80%

| Section | Weight |
|----------|--------|
| Abstract | 5% |
| Introduction | 5% |
| Literature Review | 10% |
| Model Design & Methodology | 20% |
| Implementation Details | 20% |
| Experimental Results, Analysis & Conclusion | 20% |

### CODE — 20%

| Component | Weight |
|------------|--------|
| Reproducibility | 7% |
| Code quality & documentation | 7% |
| Code organisation | 2.5% |
| Git & GitHub usage | 2.5% |

Performance alone does not determine marks.  
Clarity, reasoning, experimental validation, and engineering design matter most.
