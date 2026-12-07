# ReqScan: NLP and ML-Based Ambiguity Detection in Software Requirements

An open-source NLP and Machine Learning system with a multipage **Streamlit** dashboard for detecting ambiguity in software requirement specifications across four single-label classes: **`Clear`**, **`Vague`**, **`Subjective`**, and **`Incomplete`**.

> **Decision Support Notice:** Predictions and suggested rewrites are decision support and need human review.

---

## Development Notes

Developed with AI coding assistance (Google Antigravity) under my direction; I selected the problem, defined requirements, reviewed results and validated the data.

---

## Architecture Diagram

```mermaid
flowchart LR
    UI["Streamlit Multipage UI (app.py & pages/)"] --> DOC["Document Processing (PDF via PyMuPDF / TXT)"]
    DOC --> EXT["Heuristic Candidate Extractor (nlp/requirement_extractor.py)"]
    UI --> EXT
    EXT --> PREP["spaCy NLP Preprocessing (nlp/preprocessing.py)"]
    PREP --> FEAT["Word (1-2) & Char (3-5) TF-IDF / Tokenizer"]
    FEAT --> ML["Calibrated ML & Optional DistilBERT (models/)"]
    PREP --> RULES["Context-Aware Rule Engine with Offsets (nlp/ambiguity_rules.py)"]
    RULES --> SUG["Template Rewrite Engine (nlp/suggestion_engine.py)"]
    ML --> UNIFIED["Unified Prediction API (models/predict.py)"]
    RULES --> UNIFIED
    SUG --> UNIFIED
    UNIFIED --> DB["SQLite History Store (database/db.py)"]
    UNIFIED --> UI
```

---

## Project Structure

```text
reqscan-ambiguity-detector/
├── app.py                         # Home page & st.navigation multipage router
├── config.py                      # Paths, RANDOM_SEED=42, taxonomy, preserved stopwords, DistilBERT/TF-IDF config
├── requirements.txt               # Pinned open-source dependencies
├── LABELING_GUIDELINES.md         # Operational definitions, 5 examples/class, borderline tie-breaking rules
├── LICENSE                        # MIT License
├── README.md
├── .gitignore
├── data/
│   ├── README.md                  # Public dataset sources, DOIs, licenses, leakage controls
│   ├── build_dataset.py           # Verbatim public extraction + synthetic + handwritten builder
│   ├── requirements_dataset.csv   # 800 balanced rows (140 public + 660 synthetic, 200/class)
│   ├── handwritten_test_set.csv   # 80 held-out realistic rows (20/class, 32 keyword-light)
│   ├── user_test_set.csv          # Header-only (text,label,source) template for user real-world requirements
│   └── raw/                       # PROMISE NFR CSV & PURE XML archive
├── docs/
│   └── screenshots/               # Dashboard screenshots (see Screenshots section)
├── document_processing/
│   ├── pdf_processor.py           # PyMuPDF page-preserving extractor (rejects scanned/encrypted/empty PDFs)
│   └── text_processor.py          # Plain-text loader (UTF-8/UTF-16/CP1252, binary guard)
├── nlp/
│   ├── preprocessing.py           # spaCy cleaning, tokenization, preserved modals/negations, POS & lemmas
│   ├── ambiguity_rules.py         # Context-aware rule detector (POS/dependency) with exact char offsets
│   ├── suggestion_engine.py       # Non-generative placeholder templates + explicit assumptions
│   └── requirement_extractor.py   # Heuristic candidate extraction with checkbox selection support
├── database/
│   └── db.py                      # Parameterized SQLite storage (insert, search, filter by class/date, delete)
├── models/
│   ├── features.py                # Leak-free ColumnTransformer (word + char TF-IDF)
│   ├── train_model.py             # Group-stratified 80/20 split, 5-fold CV, calibrated Linear SVM, 1-SD check
│   ├── train_distilbert.py        # Optional CPU/GPU DistilBERT fine-tuning on identical split
│   ├── evaluate_model.py          # Evaluates traditional + DistilBERT + optional user_test_set.csv
│   ├── model_comparison.py        # Aggregates CV + test metrics with 1-SD checks & charts
│   ├── predict.py                 # Unified inference API combining ML prediction, rules, and suggestions
│   └── *.joblib                   # Saved sklearn pipelines (< 2 MB each); models/distilbert/ excluded via .gitignore
├── pages/
│   ├── 1_Requirement_Analyzer.py  # Single-requirement analyzer + "Compare all models" toggle
│   ├── 2_Document_Analyzer.py     # PDF/TXT upload, checkbox candidate review, CSV & HTML downloads
│   ├── 3_Model_Performance.py     # Live metrics loaded from saved reports/, confusion matrices, limitations
│   ├── 4_Analysis_History.py      # SQLite search, class/date filtering, inspection, delete
│   └── 5_About.py                 # Methodology, datasets, technology stack, limitations
├── utils/
│   ├── metrics.py
│   ├── visualization.py
│   └── ui_helpers.py              # @st.cache_resource model loader, accessible badges, HTML/CSV reports
├── reports/                       # Saved JSON/CSV/Markdown metrics, classification reports, PNG charts
└── tests/                         # 34 pytest tests (NLP, rules, suggestions, docs, DB, models, Streamlit UI)
```

---

## Clone, Install, and Run

```bash
# 1. Clone the repository
git clone https://github.com/manojkumar675/reqscan-ambiguity-detector.git
cd reqscan-ambiguity-detector

# 2. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Download the required spaCy English pipeline
python -m spacy download en_core_web_sm

# 5. Launch the Streamlit dashboard (works immediately with saved .joblib models)
streamlit run app.py

# 6. Run the full test suite
pytest -v tests
```

*(Optional NLTK note: Preprocessing runs directly on `spaCy` `en_core_web_sm`; no external NLTK corpus downloads are required to run or test the system.)*

---

## Regenerating the Optional DistilBERT Model

Because the fine-tuned `distilbert-base-uncased` checkpoint (`models/distilbert/model.safetensors`, ~255 MB) exceeds GitHub's file-size limits, `models/distilbert/` is excluded via `.gitignore`. All traditional TF-IDF baselines (`Logistic Regression`, `Linear SVM`, and `Random Forest`) are under 2 MB each and work out of the box; if `models/distilbert/` is absent, the Streamlit UI cleanly hides the `DistilBERT` option.

To regenerate `models/distilbert/` locally (takes **about 8 minutes on CPU** — measured at `470.2` seconds for 5 epochs with `max_length=64` and `batch_size=16`; automatically uses CUDA GPU if available):

```bash
python models/train_distilbert.py
python models/evaluate_model.py
python models/model_comparison.py
```

To retrain the traditional TF-IDF baselines as well:

```bash
python models/train_model.py
```

---

## Dataset Attribution & Leakage Controls

- **Public Requirements (`source = "public"`, 140 rows, 35/class):** Extracted verbatim from two open-source Requirements Engineering benchmarks hosted on Zenodo under **`CC BY 4.0`**:
  - **PROMISE NFR (`PROMISE-relabeled-NICE.csv`)**: Zenodo Record `14590935` (`DOI: 10.5281/zenodo.14590935`, originally compiled by Jane Cleland-Huang et al.).
  - **PURE (`requirements-xml.zip`)**: Zenodo Record `7118517` (`DOI: 10.5281/zenodo.7118517`, Ferrari, Spagnolo, & Gnesi, IEEE RE 2017).
- **Synthetic Supplement (`source = "synthetic"`, 660 rows, 165/class):** Authored across five domains (`banking`, `healthcare`, `e-commerce`, `education`, `iot`) using varied sentence structures and grouped by `pattern_group`.
- **Separate Handwritten Test Set (`source = "handwritten"`, 80 rows, 20/class):** Stored in [data/handwritten_test_set.csv](data/handwritten_test_set.csv) and never used for training or model selection, including **32 keyword-light** examples (`avoids_obvious_keywords=True`, 8/class) avoiding standard trigger terms.
- **User Test Set ([data/user_test_set.csv](data/user_test_set.csv)):** Empty `text,label,source` CSV evaluated automatically by `models/evaluate_model.py` once populated.
- **Leakage Controls:** Exact duplicate removal, near-duplicate pruning (`rapidfuzz.fuzz.token_sort_ratio >= 88`), cross-split similarity check (`< 78` against handwritten test set), and `StratifiedGroupKFold(n_splits=5)` over `pattern_group` (`640` train / `160` held-out test, zero overlapping pattern groups).

---

## Results Summary

### 5-Fold Stratified Group Cross-Validation (`n=640` Training Split)

| Model | Accuracy (mean ± std) | Macro Precision | Macro Recall | Macro-F1 (mean ± std) | Within 1 SD of Top CV? |
|---|---|---|---|---|---|
| **Logistic Regression** | `0.8063 ± 0.0305` | `0.8116 ± 0.0288` | `0.8063 ± 0.0305` | `0.8063 ± 0.0302` | **Yes** |
| **Linear SVM (Calibrated)** | `0.8234 ± 0.0339` | `0.8269 ± 0.0308` | `0.8234 ± 0.0339` | `0.8231 ± 0.0344` | **Yes** |
| **Random Forest** | `0.7500 ± 0.0438` | `0.7587 ± 0.0402` | `0.7500 ± 0.0438` | `0.7492 ± 0.0442` | No |
| **DistilBERT** | *Single split, no CV* | — | — | *Internal Val: `0.9456`* | *Single-split* |

> **Statistical Note:** `Linear SVM` (`0.8231 ± 0.0344`) and `Logistic Regression` (`0.8063 ± 0.0302`) differ by `0.0168`, which is within 1 standard deviation of 5-fold CV variance; neither model is claimed statistically best.

### Held-Out Test Split (`n=160`) & Handwritten Test Set (`n=80`)

| Model | Held-Out Acc | Held-Out F1 | Public Subset F1 (`n=22`) | Synthetic Subset F1 (`n=138`) | Handwritten Acc (`n=80`) | Handwritten F1 (`n=80`) | Keyword-Light F1 (`n=32`) |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | `0.8750` | `0.8726` | `0.8624` | `0.8736` | `0.9250` | `0.9252` | `0.8695` |
| **Linear SVM (Calibrated)** | `0.8625` | `0.8570` | `0.8624` | `0.8553` | `0.9125` | `0.9125` | `0.8413` |
| **Random Forest** | `0.8063` | `0.8052` | `0.6418` | `0.8319` | `0.8500` | `0.8506` | `0.7819` |
| **DistilBERT** *(single split)* | `0.9563` | `0.9554` | `0.8674` | `0.9703` | `0.9625` | `0.9628` | `0.9375` |

---

## Limitations

1. **Small Public Subset & Synthetic Ratio:** Only `140 / 800` main-corpus rows are verbatim public requirements (`n=22` in the held-out test split). On `heldout_public` (`n=22`), `DistilBERT` (`0.8674` F1) performs nearly identically to `Logistic Regression` and `Linear SVM` (`0.8624` F1).
2. **Implicit `Incomplete` Recall:** Omissions without explicit escape words (*if necessary*, *TBD*, *etc.*) remain the hardest class (`Linear SVM` held-out `Incomplete` recall: `0.6000`; `Logistic Regression`: `0.6750`; `DistilBERT`: `0.8500`).
3. **Short Edge-Case Disagreement:** Models can disagree on short statements (e.g., on `"The system should be secure."`, calibrated `Linear SVM` and `Logistic Regression` predict `Vague`, whereas `DistilBERT` predicts `Subjective`), underscoring why rule-based findings and human review remain essential.
4. **CPU Fine-Tuning Cost:** `DistilBERT` requires ~8 minutes on CPU for 5 epochs and is therefore optional via `models/train_distilbert.py`.

---

## Screenshots

Place dashboard screenshots in `docs/screenshots/` (for example `home.png`, `requirement_analyzer.png`, `document_analyzer.png`, `model_performance.png`, `analysis_history.png`).

---

## License

Licensed under the [MIT License](LICENSE).
