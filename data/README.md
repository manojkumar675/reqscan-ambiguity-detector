# Dataset Sources, Licensing, and Composition

This directory contains the curated training/evaluation corpus and the separate handwritten held-out test set for the **AI-Based Software Requirement Ambiguity Detection System**.

> **Transparency Notice:** No synthetic or handwritten examples are ever presented as real-world requirements. Every row carries an explicit `source` tag (`public`, `synthetic`, or `handwritten`) and `origin_ref` provenance where applicable.

---

## 1. Public Datasets Used (`source = "public"`)

Network access was available during dataset preparation, allowing retrieval of two established open-source Requirements Engineering benchmarks from Zenodo:

### A. PROMISE NFR (Relabeled / NICE Release)
- **File:** `data/raw/PROMISE-relabeled-NICE.csv`
- **Source Record:** Zenodo Record `14590935` — *[Dataset] NICE: Non-Functional Requirements Identification, Classification, and Explanation Using Small Language Models* (built on Jane Cleland-Huang's PROMISE NFR Repository).
- **DOI / URL:** `https://doi.org/10.5281/zenodo.14590935` (`https://zenodo.org/api/records/14590935/files/PROMISE-relabeled-NICE.csv/content`)
- **License:** Creative Commons Attribution 4.0 International (`CC BY 4.0`; original PROMISE repository under `CC BY-SA 3.0`).
- **Usage:** Verbatim extraction of real software requirement statements across multiple industrial/academic projects (`ProjectID` 1–15), annotated into our 4-class ambiguity taxonomy (`Clear`, `Vague`, `Subjective`, `Incomplete`) according to `LABELING_GUIDELINES.md`.

### B. PURE (PUblic REquirements Dataset)
- **File:** `data/raw/PURE-requirements-xml.zip`
- **Source Record:** Zenodo Record `7118517` — *PURE: a Dataset of Public Requirements Documents* (Ferrari, Spagnolo, & Gnesi, IEEE RE 2017).
- **DOI / URL:** `https://doi.org/10.5281/zenodo.7118517` (`https://zenodo.org/api/records/7118517/files/requirements-xml.zip/content`)
- **License:** `CC BY 4.0` (Zenodo metadata; compiled from publicly available web SRS documents with due diligence).
- **Usage:** Verbatim extraction of `<text_body>` requirement clauses from diverse real SRS XML files (`cctns.xml`, `gamma j.xml`, `gemini.xml`, `themas.xml`, `tcs.xml`, `phin.xml`, `eirene`, `ertms.xml`, `keepass.xml`, `peering.xml`, `blitdraft.xml`).

---

## 2. Synthetic Requirements (`source = "synthetic"`)

Because public RE datasets (PROMISE / PURE) primarily annotate requirement *type* (Functional vs. Quality/NFR) rather than ambiguity categories, and exhibit heavy class skew when re-annotated for ambiguity, we supplement public rows with **authored synthetic requirements** spanning five target domains:
- `banking`
- `healthcare`
- `e-commerce`
- `education`
- `iot`

Synthetic sentences are written using varied syntactic structures (active voice, passive voice, conditional clauses, user stories, negative security constraints, hardware/protocol tolerances, and SLA definitions) rather than repetitive slot-filling templates. Every item carries a `pattern_group` ID used during `StratifiedGroupKFold` splitting so related phrasings never straddle training and held-out test sets.

---

## 3. Separate Handwritten Test Set (`source = "handwritten"`)

- **File:** `data/handwritten_test_set.csv`
- **Purpose:** Strictly held-out final evaluation benchmark (**never** used during training, hyperparameter selection, or cross-validation).
- **Composition:** 80 realistic requirements (20 per class) written in distinct engineering genres (API specs, Kubernetes/DevOps runbooks, clinical compliance notes, embedded firmware specs, legacy change requests), including a dedicated **keyword-light diagnostic subset** (`avoids_obvious_keywords = True`, 8 per class = 32 rows) that avoids cliché trigger words (`quickly`, `efficiently`, `user-friendly`, `if necessary`, `etc.`, `TBD`) to test generalization beyond surface keyword memorization.

---

## 4. Rebuilding & Leakage Checks

Run from the repository root:

```bash
python data/build_dataset.py
```

The builder enforces:
1. Exact normalized duplicate removal.
2. Within-dataset near-duplicate removal using `rapidfuzz.fuzz.token_sort_ratio >= 88`.
3. Cross-split similarity verification ensuring zero pairs between `requirements_dataset.csv` and `handwritten_test_set.csv` reach `token_sort_ratio >= 78`.
