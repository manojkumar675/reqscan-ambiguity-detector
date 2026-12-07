"""Central configuration for the AI-Based Software Requirement Ambiguity Detection System."""

from pathlib import Path

# Project directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"

# Dataset & database file paths
DATASET_PATH: Path = DATA_DIR / "requirements_dataset.csv"
HANDWRITTEN_TEST_PATH: Path = DATA_DIR / "handwritten_test_set.csv"
USER_TEST_PATH: Path = DATA_DIR / "user_test_set.csv"
DATABASE_PATH: Path = BASE_DIR / "database" / "ambiguity_detector.db"

# Reproducibility
RANDOM_SEED: int = 42

# Single-label taxonomy (ordered canonically)
CLASSES: list[str] = ["Clear", "Vague", "Subjective", "Incomplete"]
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(CLASSES)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(CLASSES)}

# NLP Preprocessing configuration
SPACY_MODEL: str = "en_core_web_sm"

# Words that must NEVER be stripped as stopwords because they carry deontic,
# conditional, negation, or quantifier cues essential to ambiguity detection.
PRESERVED_STOPWORDS: frozenset[str] = frozenset(
    {
        # Negations
        "not",
        "no",
        "nor",
        "never",
        "neither",
        "none",
        "nothing",
        "nowhere",
        "without",
        "n't",
        "cannot",
        # Modals & deontic obligation verbs
        "shall",
        "must",
        "should",
        "will",
        "would",
        "may",
        "might",
        "can",
        "could",
        "need",
        "ought",
        # Conditionals, temporal triggers, and scope markers (Incomplete cues)
        "if",
        "when",
        "whenever",
        "unless",
        "until",
        "where",
        "while",
        "before",
        "after",
        "once",
        "as",
        "within",
        "under",
        "per",
        "during",
        "above",
        "below",
        "between",
        "from",
        "to",
        # Quantifiers & scalar modifiers (Vague vs Clear cues)
        "every",
        "only",
        "all",
        "any",
        "more",
        "less",
        "most",
        "least",
        "few",
        "many",
        "several",
        "various",
        "some",
        "such",
        "up",
        "enough",
        "too",
    }
)

# Leakage control & split configuration
NEAR_DUPLICATE_THRESHOLD: int = 88
CROSS_SPLIT_SIMILARITY_THRESHOLD: int = 78
OUTER_N_SPLITS: int = 5  # 80% train / 20% held-out test via StratifiedGroupKFold
CV_N_SPLITS: int = 5     # 5-fold stratified group CV on training set

# TF-IDF feature parameters (word + character n-grams)
WORD_TFIDF_PARAMS: dict = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "lowercase": False,  # already lowercased during preprocessing
    "token_pattern": r"(?u)\b[\w%.-]+\b",
}

CHAR_TFIDF_PARAMS: dict = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 3,
    "max_df": 0.95,
    "sublinear_tf": True,
    "lowercase": True,
}

# Model artifact names saved in models/
MODEL_FILES: dict[str, str] = {
    "Logistic Regression": "logistic_regression.joblib",
    "Linear SVM": "linear_svm.joblib",
    "Random Forest": "random_forest.joblib",
}
BEST_MODEL_FILENAME: str = "best_model.joblib"
METADATA_FILENAME: str = "model_metadata.json"

# DistilBERT fine-tuning configuration (CPU-compatible defaults; auto-uses CUDA if available)
DISTILBERT_DIR: Path = MODELS_DIR / "distilbert"
DISTILBERT_MODEL_NAME: str = "distilbert-base-uncased"
DISTILBERT_MAX_LENGTH: int = 64
DISTILBERT_BATCH_SIZE: int = 16
DISTILBERT_EPOCHS: int = 5
DISTILBERT_LR: float = 3e-5
