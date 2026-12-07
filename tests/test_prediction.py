"""Unit tests for models/predict.py unified prediction API and expected behaviors."""

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from models.predict import predict_batch, predict_requirement


def test_saved_models_exist() -> None:
    assert (config.MODELS_DIR / config.BEST_MODEL_FILENAME).exists()
    assert (config.MODELS_DIR / config.METADATA_FILENAME).exists()
    for fname in config.MODEL_FILES.values():
        assert (config.MODELS_DIR / fname).exists()


def test_unified_predict_api_schema_and_calibration() -> None:
    res = predict_requirement(
        "The portal should load quickly and provide an intuitive dashboard.",
        model_name="Linear SVM",
    )
    assert res["predicted_label"] in config.CLASSES
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["confidence_type"] == "calibrated_probability"
    assert res["confidence_is_probability"] is True
    assert set(res["class_probabilities"].keys()) == set(config.CLASSES)
    assert sum(res["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert res["model_used"] == "Linear SVM"

    # Rule findings include exact character offsets and suggestions
    assert len(res["rule_findings"]) >= 2
    for rf in res["rule_findings"]:
        assert res["text"][rf["start_char"] : rf["end_char"]] == rf["matched_text"]
    assert len(res["suggestions"]) >= 1
    assert "human validation" in res["suggestions"][0]["label"].lower()


@pytest.mark.parametrize(
    "text,allowed_labels",
    [
        ("The system should respond quickly.", {"Vague"}),
        ("The application should support 500 concurrent users.", {"Clear"}),
        ("The interface should be attractive.", {"Subjective"}),
        ("The system should be secure.", {"Vague", "Incomplete"}),
        (
            "The application should display the dashboard within 2 seconds for 95% of requests under 500 concurrent users.",
            {"Clear"},
        ),
    ],
)
def test_predict_requirement_on_benchmark_sentences(
    text: str, allowed_labels: set[str]
) -> None:
    res = predict_requirement(text)
    assert res["predicted_label"] in allowed_labels


def test_predict_supports_all_candidate_models() -> None:
    sample = "The user interface must be intuitive and easy to learn."
    models_to_test = list(config.MODEL_FILES.keys())
    if (config.DISTILBERT_DIR / "config.json").exists():
        models_to_test.append("DistilBERT")

    for model_name in models_to_test:
        res = predict_requirement(sample, model_name=model_name)
        assert res["model_used"] == model_name
        assert res["predicted_label"] in config.CLASSES
        assert res["confidence_is_probability"] is True


def test_predict_batch_and_secondary_issue_reporting() -> None:
    texts = [
        "The dashboard shall respond quickly and look attractive if necessary.",
        "The system shall refresh sensor metrics every 10 seconds with 99.5% uptime.",
    ]
    results = predict_batch(texts)
    assert len(results) == 2
    assert len(results[0]["secondary_issues"]) >= 1


def test_predict_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        predict_requirement("   ")
    with pytest.raises(TypeError):
        predict_requirement(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        predict_requirement("Valid text.", model_name="NonExistentModel")


def test_user_test_set_loader_handles_empty_and_populated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from models.evaluate_model import _load_user_test_set

    empty_csv = tmp_path / "user_empty.csv"
    empty_csv.write_text("text,label,source\n", encoding="utf-8")
    monkeypatch.setattr(config, "USER_TEST_PATH", empty_csv)
    assert _load_user_test_set() is None

    populated_csv = tmp_path / "user_filled.csv"
    populated_csv.write_text(
        "text,label,source\n"
        '"The system shall respond within 200 ms.",Clear,user\n'
        '"The dashboard should feel attractive.",Subjective,user\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "USER_TEST_PATH", populated_csv)
    loaded = _load_user_test_set()
    assert loaded is not None and len(loaded) == 2
