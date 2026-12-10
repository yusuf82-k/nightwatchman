# NeuraHack 2026 — Project README

**Competition:** NeuraHack 2026 — 6-Class SMS Scam & Spam Detection  
**Organizer:** NSUCEC, North South University, Bangladesh  
**Platform:** Kaggle Community Competition (24-hour, Nov 26–27, 2026)  
**Evaluation Metric:** Macro F1 Score

---

## Team Information

> _Fill in your team name and team code before packaging the ZIP submission._

| Field | Value |
|-------|-------|
| Team Name | _(your team name)_ |
| Team Code | _(your team code)_ |
| Submission File | `submission.csv` |

---

## Problem Statement

Classify SMS messages sent in Bangladesh into 6 categories:

| Label | Class Description |
|-------|------------------|
| 0 | Benign / Noise / Legitimate (receipts, chats, OTP confirmations) |
| 1 | Account Takeover / Credential Phishing |
| 2 | Fake Prize / Cashback / Lottery Scam |
| 3 | Fake Job / Task / Investment Fraud |
| 4 | Fake Delivery / Courier / Parcel Scam |
| 5 | Legitimate Marketing / Promotional Ads |

---

## Project Structure

```
NeuraHack_2026/
├── data/
│   ├── sample.csv              # 86 labeled training examples (DO NOT MODIFY)
│   ├── test.csv                # 500,000 unlabeled test messages
│   └── sample_submission.csv   # Submission schema reference
├── notebooks/
│   ├── 01_eda_and_project_analysis.ipynb    # Exploratory Data Analysis
│   ├── 02_baseline_model_training.ipynb     # Phase 1: Baseline models
│   └── 03_final_model_training.ipynb        # Phase 3: Final model (run this on Kaggle)
├── outputs/
│   ├── submission.csv                        # Final predictions (500,000 rows, id,label)
│   ├── final_model.joblib                    # Trained pipeline on all 86 rows
│   ├── final_model_report.md                 # Detailed final model report
│   ├── phase2_error_analysis.md              # Error analysis on baseline predictions
│   ├── phase3_model_comparison.csv           # All Phase 3 model results
│   ├── phase3_validation_report.md           # Phase 3 methodology and results
│   ├── baseline_validation_report.md         # Phase 1 baseline results
│   ├── baseline_model_comparison.csv         # Phase 1 model comparison
│   ├── baseline_oof_predictions.csv          # Phase 1 OOF predictions
│   └── baseline_confusion_matrices.png       # Phase 1 confusion matrices
├── rulebook/
│   └── NeuraHack_2026_Rulebook_v1.3.pdf
├── .env                                      # Required by rulebook (no API keys used)
└── README.md                                 # This file
```

---

## Approach Summary

### Method: Hybrid TF-IDF + Bilingual Domain Features + Soft Voting Ensemble

**Three phases of development:**

1. **Phase 1 — Baseline:** Word + character TF-IDF with LinearSVM → OOF Macro F1 = 0.5452
2. **Phase 2 — Error Analysis:** Identified key weaknesses in Class 2 (Prize) and Class 5 (Promo) classification; found adversarial patterns (Cyrillic homoglyphs, zero-width characters) in test data
3. **Phase 3 — Improved Model:** Added text normalization layer + 29 bilingual domain features → OOF Macro F1 = **0.9248**

**Final Model: `Hybrid_SoftVote_LR_SVM_CNB`**
- Text: NFKC + Cyrillic→Latin + zero-width removal → Bengali-safe word(1,2)+char_wb(3,5) TF-IDF
- Features: 29 bilingual domain features (OTP safety, receipt signals, prize/job/courier/promo cues)
- Classifier: Soft voting of LogReg + CalibratedLinearSVC + ComplementNB

---

## Validation Results

| Model | OOF Macro F1 |
|-------|-------------|
| Phase 1 Baseline (Combined TF-IDF + LinearSVM) | 0.5452 |
| **Final Model (Hybrid SoftVote Ensemble)** | **0.9248** |

**Per-class F1 (Final Model):**

| Class | F1 |
|-------|----|
| 0 — Benign | 0.952 |
| 1 — Credential Phishing | 0.880 |
| 2 — Prize Scam | 0.889 |
| 3 — Job Fraud | 1.000 |
| 4 — Delivery Scam | 0.947 |
| 5 — Legitimate Promo | 0.880 |

---

## How to Reproduce

### On Kaggle (recommended)
1. Upload `notebooks/03_final_model_training.ipynb` as a Kaggle Notebook
2. Add the competition dataset as input (or upload `data/sample.csv` and `data/test.csv`)
3. Click **Run All** — the notebook auto-discovers input files
4. Download `submission.csv` from `/kaggle/working/submission.csv`

### Locally
```bash
pip install scikit-learn pandas numpy joblib matplotlib seaborn
cd notebooks
jupyter nbconvert --to notebook --execute 03_final_model_training.ipynb
```
_Expected runtime: ~240 seconds (char-level TF-IDF on 500,000 rows)_

---

## Important Notes

### Submission Format Conflict
The `sample_submission.csv` has 5 columns (`id,label,techniques,action,confidence`).
The official NeuraHack 2026 Rulebook (nsucec.com) specifies **exactly 2 columns: `id,label`**.
**This submission uses the 2-column format per the official rulebook.**

### No GPU Required
The entire pipeline is CPU-only. No PyTorch, TensorFlow, or transformers library needed.

### No External Data
Only the competition-provided `sample.csv` (86 rows) was used for training.

---

## Libraries Used

| Library | Version | Purpose |
|---------|---------|---------|
| scikit-learn | ≥1.3 | TF-IDF, SVM, LogReg, CNB, CV |
| pandas | ≥1.5 | Data loading and manipulation |
| numpy | ≥1.24 | Numerical operations |
| joblib | ≥1.2 | Model serialization |
| matplotlib | ≥3.5 | Confusion matrix plots |
| seaborn | ≥0.12 | Heatmap visualization |

---

## Random Seeds

All experiments use `SEED = 42` for complete reproducibility.
