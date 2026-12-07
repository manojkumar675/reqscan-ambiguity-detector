# Model Comparison Report

## 1. 5-Fold Stratified Group Cross-Validation (Training Split, n=640)

> **Statistical Comparison Note:** Top models are within 1 standard deviation of each other in 5-fold CV (Linear SVM, Logistic Regression); differences are within CV noise, so no single model is claimed statistically best. Linear SVM is saved as the default tie-break artifact.

| Model | Accuracy (mean ± std) | Macro Precision | Macro Recall | Macro-F1 (mean ± std) | Within 1 SD of Top CV? |
|---|---|---|---|---|---|
| Logistic Regression | 0.8063 ± 0.0305 | 0.8116 ± 0.0288 | 0.8063 ± 0.0305 | 0.8063 ± 0.0302 | Yes |
| Linear SVM | 0.8234 ± 0.0339 | 0.8269 ± 0.0308 | 0.8234 ± 0.0339 | 0.8231 ± 0.0344 | Yes |
| Random Forest | 0.7500 ± 0.0438 | 0.7587 ± 0.0402 | 0.7500 ± 0.0438 | 0.7492 ± 0.0442 | No |
| DistilBERT | N/A (single split) | N/A | N/A | Val: 0.9456 | Single-split (not in CV) |

## 2. Held-Out Test Split (n=160) & Separate Handwritten Test Set (n=80)

| Model | Held-Out Acc | Held-Out F1 | Held-Out Public F1 | Held-Out Synthetic F1 | Handwritten Acc | Handwritten F1 | Keyword-Light Acc (n=32) | Keyword-Light F1 (n=32) |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8750 | 0.8726 | 0.8624 | 0.8736 | 0.9250 | 0.9252 | 0.8750 | 0.8695 |
| Linear SVM | 0.8625 | 0.8570 | 0.8624 | 0.8553 | 0.9125 | 0.9125 | 0.8438 | 0.8413 |
| Random Forest | 0.8063 | 0.8052 | 0.6418 | 0.8319 | 0.8500 | 0.8506 | 0.7812 | 0.7819 |
| DistilBERT | 0.9563 | 0.9554 | 0.8674 | 0.9703 | 0.9625 | 0.9628 | 0.9375 | 0.9375 |

## Keyword-Memorization Sanity Check

The handwritten test set includes 32 requirements (`avoids_obvious_keywords=True`, 8 per class) written without standard lexical triggers (such as *quickly*, *efficiently*, *user-friendly*, *attractive*, *if necessary*, *when required*, *etc.*, or *TBD*). Comparing overall handwritten Macro-F1 vs. `Keyword-Light F1` quantifies reliance on surface cue keywords versus broader linguistic context.
