"""Fine-tune distilbert-base-uncased on the exact same pattern_group-aware split.

Uses ``reports/split_manifest.json`` (created by ``models/train_model.py``) so
training, internal validation, and held-out testing preserve zero ``pattern_group``
leakage and remain directly comparable with the traditional TF-IDF baselines.
Auto-uses CUDA GPU if available; falls back to CPU-friendly hyperparameters
(small batch size, short sequence length, few epochs).
"""

from __future__ import annotations

import json
import random
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from nlp.preprocessing import clean_text
from utils.metrics import compute_classification_metrics


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class RequirementTextDataset(Dataset):
    """Tokenized PyTorch dataset for single-label requirement classification."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int] | None,
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> None:
        cleaned = [clean_text(str(t)) for t in texts]
        self.encodings = tokenizer(
            cleaned,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = (
            torch.tensor(list(labels), dtype=torch.long)
            if labels is not None
            else None
        )

    def __len__(self) -> int:
        return int(self.encodings["input_ids"].size(0))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


@lru_cache(maxsize=2)
def _load_distilbert_bundle(target_dir_str: str) -> tuple[AutoTokenizer, AutoModelForSequenceClassification, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(target_dir_str)
    model = AutoModelForSequenceClassification.from_pretrained(target_dir_str)
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_distilbert(
    texts: Sequence[str],
    model_dir: str | Path | None = None,
    batch_size: int = 32,
) -> tuple[list[str], np.ndarray]:
    """Run inference with the saved DistilBERT model and return labels + softmax probs."""
    target_dir = Path(model_dir) if model_dir is not None else config.DISTILBERT_DIR
    if not (target_dir / "config.json").exists():
        raise FileNotFoundError(
            f"Saved DistilBERT model not found in {target_dir}. "
            "Run python models/train_distilbert.py first."
        )

    tokenizer, model, device = _load_distilbert_bundle(str(target_dir.resolve()))

    ds = RequirementTextDataset(
        texts,
        labels=None,
        tokenizer=tokenizer,
        max_length=config.DISTILBERT_MAX_LENGTH,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    all_probs: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            all_probs.append(probs)

    prob_matrix = np.vstack(all_probs)
    pred_indices = np.argmax(prob_matrix, axis=1)
    pred_labels = [config.ID_TO_LABEL[int(i)] for i in pred_indices]
    return pred_labels, prob_matrix


def train_distilbert() -> dict:
    """Fine-tune DistilBERT on the same 80% train split and save best val checkpoint."""
    manifest_path = config.REPORTS_DIR / "split_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run models/train_model.py first so DistilBERT "
            "uses the exact same train/test split."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    _set_seeds(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DistilBERT device: {device} | max_len={config.DISTILBERT_MAX_LENGTH}")

    full_df = pd.read_csv(config.DATASET_PATH)
    train_id_set = set(manifest["train_ids"])
    heldout_id_set = set(manifest["heldout_test_ids"])

    train_full_df = full_df[full_df["id"].isin(train_id_set)].reset_index(drop=True)
    heldout_df = full_df[full_df["id"].isin(heldout_id_set)].reset_index(drop=True)
    assert not (
        set(train_full_df["pattern_group"]) & set(heldout_df["pattern_group"])
    ), "Pattern group leakage detected!"

    # Carve a pattern_group-aware internal validation split inside the 80% train set
    sgkf = StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=config.RANDOM_SEED
    )
    sub_tr_idx, sub_val_idx = next(
        sgkf.split(
            train_full_df["text"],
            train_full_df["label"],
            train_full_df["pattern_group"],
        )
    )
    sub_tr_df = train_full_df.iloc[sub_tr_idx].reset_index(drop=True)
    sub_val_df = train_full_df.iloc[sub_val_idx].reset_index(drop=True)
    assert not (
        set(sub_tr_df["pattern_group"]) & set(sub_val_df["pattern_group"])
    ), "Internal train/val pattern_group leakage!"

    print(
        f"DistilBERT internal split | Train: {len(sub_tr_df)} | "
        f"Val: {len(sub_val_df)} | Held-out Test (untouched): {len(heldout_df)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(config.DISTILBERT_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.DISTILBERT_MODEL_NAME,
        num_labels=len(config.CLASSES),
        id2label=config.ID_TO_LABEL,
        label2id=config.LABEL_TO_ID,
    )
    model.to(device)

    tr_labels = [config.LABEL_TO_ID[lbl] for lbl in sub_tr_df["label"]]
    val_labels_int = [config.LABEL_TO_ID[lbl] for lbl in sub_val_df["label"]]
    val_labels_str = sub_val_df["label"].tolist()

    tr_ds = RequirementTextDataset(
        sub_tr_df["text"].tolist(),
        tr_labels,
        tokenizer,
        config.DISTILBERT_MAX_LENGTH,
    )
    val_ds = RequirementTextDataset(
        sub_val_df["text"].tolist(),
        val_labels_int,
        tokenizer,
        config.DISTILBERT_MAX_LENGTH,
    )

    tr_loader = DataLoader(
        tr_ds, batch_size=config.DISTILBERT_BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.DISTILBERT_BATCH_SIZE * 2, shuffle=False
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.DISTILBERT_LR, weight_decay=0.01
    )
    total_steps = len(tr_loader) * config.DISTILBERT_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    config.DISTILBERT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    best_epoch = 0
    history: list[dict] = []
    start_time = time.perf_counter()

    for epoch in range(1, config.DISTILBERT_EPOCHS + 1):
        ep_start = time.perf_counter()
        model.train()
        total_loss = 0.0

        for batch in tr_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        avg_train_loss = total_loss / max(1, len(tr_loader))

        # Validation evaluation
        model.eval()
        val_preds_idx: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                logits = model(
                    input_ids=input_ids, attention_mask=attention_mask
                ).logits
                val_preds_idx.extend(torch.argmax(logits, dim=-1).cpu().tolist())

        val_preds_str = [config.ID_TO_LABEL[i] for i in val_preds_idx]
        val_metrics = compute_classification_metrics(val_labels_str, val_preds_str)
        val_f1 = float(val_metrics["f1_macro"])
        val_acc = float(val_metrics["accuracy"])
        ep_secs = time.perf_counter() - ep_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_f1_macro": round(val_f1, 4),
                "epoch_seconds": round(ep_secs, 2),
            }
        )
        print(
            f"[Epoch {epoch}/{config.DISTILBERT_EPOCHS}] "
            f"loss={avg_train_loss:.4f} | val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f} ({ep_secs:.1f}s)"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            model.save_pretrained(str(config.DISTILBERT_DIR))
            tokenizer.save_pretrained(str(config.DISTILBERT_DIR))

    total_secs = time.perf_counter() - start_time
    summary = {
        "base_model": config.DISTILBERT_MODEL_NAME,
        "device": str(device),
        "random_seed": config.RANDOM_SEED,
        "max_length": config.DISTILBERT_MAX_LENGTH,
        "batch_size": config.DISTILBERT_BATCH_SIZE,
        "epochs": config.DISTILBERT_EPOCHS,
        "learning_rate": config.DISTILBERT_LR,
        "internal_train_rows": int(len(sub_tr_df)),
        "internal_val_rows": int(len(sub_val_df)),
        "best_epoch": best_epoch,
        "best_val_f1_macro": best_val_f1,
        "training_seconds": round(total_secs, 2),
        "history": history,
    }
    with open(
        config.DISTILBERT_DIR / "distilbert_training_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    print(
        f"\nDistilBERT fine-tuning finished in {total_secs:.1f}s. "
        f"Best internal val macro-F1: {best_val_f1:.4f} at epoch {best_epoch}."
    )
    return summary


if __name__ == "__main__":
    train_distilbert()
