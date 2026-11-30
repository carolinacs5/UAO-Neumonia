"""Pruebas de orquestación y resultados marcados (JPS-012, JPS-013)."""

from __future__ import annotations

import numpy as np
import pytest

from neumonia.errors import ModelUnavailableError
from neumonia.service import Prediction, analyze, format_prediction


def test_prediction_as_dict_contains_metadata() -> None:
    result = Prediction("normal", 91.2, np.zeros((2, 2, 3)), True).as_dict()
    assert result["label"] == "normal" and result["demo"] is True
    assert "DEMOSTRACIÓN" in result["notice"]


def test_prediction_summary_flags_demo() -> None:
    text = Prediction("viral", 50.0, np.zeros((1,)), True).summary()
    assert text.startswith("[MODO DEMOSTRACIÓN")


def test_prediction_summary_of_real_model_has_no_banner() -> None:
    text = Prediction("viral", 50.0, np.zeros((1,)), False).summary()
    assert "DEMOSTRACIÓN" not in text and "50.00%" in text


def test_analyze_in_demo_mode_without_model_file(sample_bgr: np.ndarray) -> None:
    result = analyze(sample_bgr, demo=True)
    assert isinstance(result, Prediction) and result.demo is True
    assert result.label in ("bacteriana", "normal", "viral")


def test_analyze_calls_injected_model_once(sample_bgr: np.ndarray, fake_model) -> None:
    result = analyze(sample_bgr, model=fake_model, generate_visual=False)
    assert fake_model.calls == 1 and result.label == "normal"


def test_analyze_reuses_single_batch(sample_bgr: np.ndarray, fake_model) -> None:
    analyze(sample_bgr, model=fake_model, generate_visual=False)
    assert len(fake_model.batches) == 1


def test_analyze_without_visualization_returns_empty_heatmap(
    sample_bgr: np.ndarray, fake_model
) -> None:
    result = analyze(sample_bgr, model=fake_model, generate_visual=False)
    assert result.heatmap.shape == (1, 1)


def test_analyze_respects_demo_environment(
    sample_bgr: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "true")
    assert analyze(sample_bgr).demo is True


def test_analyze_propagates_missing_model(
    sample_bgr: np.ndarray, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setenv("NEUMONIA_MODEL_PATH", str(tmp_path / "no_existe.h5"))
    with pytest.raises(ModelUnavailableError):
        analyze(sample_bgr, demo=False)


def test_format_prediction_delegates_to_summary(sample_bgr: np.ndarray) -> None:
    result = analyze(sample_bgr, demo=True)
    assert format_prediction(result) == result.summary()
