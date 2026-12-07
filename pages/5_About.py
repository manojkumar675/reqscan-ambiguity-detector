"""About page: project overview, stack, NLP/ML methodology, datasets, and limitations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.ui_helpers import configure_page, render_disclaimer

configure_page("About", "ℹ️")

st.title("About the Project")
st.caption("M.Tech CSE Mini Project: AI-Based Software Requirement Ambiguity Detection System")
render_disclaimer()

st.markdown(
    """
    ### Overview
    This application detects ambiguity in natural-language software requirements across four
    mutually exclusive categories (**`Clear`**, **`Vague`**, **`Subjective`**, **`Incomplete`**)
    and pairs statistical machine learning predictions with context-aware rule highlighting
    and non-generative rewrite templates.

    ### Open-Source Technology Stack
    - **Language & Core:** Python 3.12, `pandas`, `numpy`, `scipy`, `joblib`
    - **NLP & Rules:** `spaCy` (`en_core_web_sm`) for lemmatization, POS tagging, and dependency context; `rapidfuzz` for deduplication checks
    - **Machine Learning & Deep Learning:** `scikit-learn` (`LogisticRegression`, Platt-calibrated `CalibratedClassifierCV(LinearSVC)`, `RandomForestClassifier`, word + character n-gram `TfidfVectorizer`) and `PyTorch` + Hugging Face `Transformers` (`distilbert-base-uncased`)
    - **Document Processing & Storage:** `PyMuPDF` (`pymupdf`) for page-preserving PDF extraction, `sqlite3` for parameterized audit storage
    - **Dashboard & Testing:** `Streamlit` and `pytest`

    ### ML & NLP Methodology
    1. **Leakage Control:** Exact normalized duplicates and near-duplicates (`token_sort_ratio >= 88`) are removed, and outer/inner `StratifiedGroupKFold` splits group by `pattern_group` so similar phrasings or project terms never appear in both train and test.
    2. **Stopword Preservation:** Negations (`not`, `never`, `without`), deontic modals (`shall`, `must`, `should`), conditional triggers (`if`, `when`, `unless`, `until`), and quantifiers (`several`, `many`, `various`) are explicitly retained during preprocessing.
    3. **Model Separation:** Machine learning predictions (`Model prediction`) and spaCy-contextualized rule findings (`Rule-based findings`) are computed and displayed independently so users can inspect exact trigger spans alongside calibrated or softmax model scores.
    4. **Non-Generative Templates:** Rewrite suggestions use deterministic placeholder templates (`[X seconds]`, `[N users]`, `[percentile]`) labeled as examples requiring human validation, explicitly listing assumptions rather than inventing requirements via external LLMs.

    ### Dataset Sources & Licenses
    - **PROMISE NFR (`PROMISE-relabeled-NICE.csv`):** Zenodo Record `14590935` (`DOI: 10.5281/zenodo.14590935`, `CC BY 4.0`).
    - **PURE (`requirements-xml.zip`):** Zenodo Record `7118517` (`DOI: 10.5281/zenodo.7118517`, `CC BY 4.0`).
    - **Authored Synthetic Supplement:** `660` domain-varied requirements across `banking`, `healthcare`, `e-commerce`, `education`, and `iot`.
    - **Separate Handwritten Test Set (`data/handwritten_test_set.csv`):** `80` held-out requirements (`20/class`), including `32` keyword-light items (`avoids_obvious_keywords=True`).
    - **User Real-World Set (`data/user_test_set.csv`):** Empty template ready for custom real-world evaluation rows.

    ### Honest Limitations
    - Synthetic requirements make up `660 / 800` main-corpus rows (`140` verbatim public rows); the public held-out subset is small (`n=22`).
    - Implicit `Incomplete` requirements lacking trigger keywords remain harder for n-gram models (`Linear SVM` held-out `Incomplete` recall `0.6000`).
    - On the small public held-out subset (`n=22`), `DistilBERT` (`0.8674` F1) performs nearly identically to TF-IDF `Logistic Regression` and `Linear SVM` (`0.8624` F1) despite taking `470.2s` (~7.8 min) to fine-tune on CPU.
    """
)
