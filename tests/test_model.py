"""Pruebas de carga de modelo y clasificación (JPS-002, JPS-012, JPS-013)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from src import load_model as model
from src.errors import DependencyMissingError, ModelUnavailableError, PredictionError


def test_demo_model_returns_three_probabilities() -> None:
    output = model.DemoModel().predict(np.zeros((1, 4, 4, 1)))
    assert output.shape == (1, 3)
    assert output.sum() == pytest.approx(1.0)


def test_demo_model_is_deterministic() -> None:
    first = model.DemoModel().predict(np.ones((1, 4, 4, 1)))
    second = model.DemoModel().predict(np.ones((1, 4, 4, 1)))
    assert np.array_equal(first, second)


def test_demo_model_is_flagged_as_not_clinical() -> None:
    assert model.DemoModel().is_demo is True


def test_load_model_forces_demo_without_files() -> None:
    assert isinstance(model.load_model(force_demo=True), model.DemoModel)


def test_load_model_respects_demo_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "yes")
    assert isinstance(model.load_model(force_demo=None), model.DemoModel)


def test_load_model_raises_when_file_missing(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError, match="--demo"):
        model.load_model(tmp_path / "missing.h5")


def test_load_model_uses_injected_loader(tmp_path: Path) -> None:
    target = tmp_path / "real.h5"
    target.write_bytes(b"weights")
    sentinel = object()
    assert model.load_model(target, loader=lambda path: sentinel) is sentinel


def test_load_model_reports_missing_tensorflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "real.h5"
    target.write_bytes(b"weights")
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    with pytest.raises(DependencyMissingError, match="tensorflow"):
        model.load_model(target)


def test_predict_probabilities_normalizes_output() -> None:
    fake = type("M", (), {"predict": lambda self, batch: np.array([2.0, 2.0, 4.0])})()
    result = model.predict_probabilities(fake, np.zeros((1,)))
    assert result.sum() == pytest.approx(1.0)
    assert result[0, 2] == pytest.approx(0.5)


def test_predict_probabilities_accepts_1d_output() -> None:
    fake = type("M", (), {"predict": lambda self, batch: np.array([0.2, 0.3, 0.5])})()
    assert model.predict_probabilities(fake, np.zeros((1,))).shape == (1, 3)


def test_predict_probabilities_rejects_wrong_class_count() -> None:
    fake = type("M", (), {"predict": lambda self, batch: np.array([[0.5, 0.5]])})()
    with pytest.raises(PredictionError, match="3 clases"):
        model.predict_probabilities(fake, np.zeros((1,)))


def test_predict_probabilities_rejects_nonfinite() -> None:
    fake = type("M", (), {"predict": lambda self, batch: np.array([[np.nan, 0, 1]])})()
    with pytest.raises(PredictionError, match="no finitos"):
        model.predict_probabilities(fake, np.zeros((1,)))


def test_classify_probabilities_returns_label_and_percentage() -> None:
    label, percentage = model.classify_probabilities(np.array([[0.1, 0.8, 0.1]]))
    assert label == "normal" and percentage == pytest.approx(80.0)


def test_predict_label_returns_probabilities(fake_model) -> None:
    label, percentage, probabilities = model.predict_label(fake_model, np.zeros((1,)))
    assert label == "normal" and probabilities.shape == (1, 3)
    assert percentage == pytest.approx(70.0)
