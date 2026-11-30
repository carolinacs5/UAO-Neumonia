"""Pruebas del integrador (patrón AAA: Arrange, Act, Assert)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src import integrator


def _png_bytes(size: int = 64) -> bytes:
    pixels = np.random.default_rng(3).integers(0, 255, (size, size), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def test_analyze_returns_probabilities_per_class(sample_bgr, fake_model) -> None:
    # Arrange: modelo falso que devuelve probabilidades conocidas
    # Act
    result = integrator.analyze(sample_bgr, model=fake_model, generate_visual=False)
    # Assert
    assert set(result.probabilities) == {"bacteriana", "normal", "viral"}
    assert sum(result.probabilities.values()) == pytest.approx(100.0)


def test_prediction_low_confidence_flag() -> None:
    # Arrange
    weak = integrator.Prediction("viral", 45.0, np.zeros((1, 1)), False)
    strong = integrator.Prediction("viral", 95.0, np.zeros((1, 1)), False)
    # Act / Assert
    assert weak.low_confidence is True
    assert strong.low_confidence is False


def test_model_status_reports_demo_when_file_is_missing(monkeypatch, tmp_path) -> None:
    # Arrange
    monkeypatch.setenv("NEUMONIA_MODEL_PATH", str(tmp_path / "no_existe.h5"))
    # Act
    status = integrator.model_status()
    # Assert
    assert status.available is False and status.demo is True


def test_analyze_upload_in_demo_mode_returns_original_and_prediction() -> None:
    # Arrange
    data = _png_bytes()
    # Act
    result = integrator.analyze_upload("radiografia.png", data, force_demo=True)
    # Assert
    assert result.original.size == (64, 64)
    assert result.prediction.demo is True
    assert result.filename == "radiografia.png"


def test_analyze_upload_rejects_corrupt_file() -> None:
    # Arrange
    data = b"esto-no-es-una-imagen"
    # Act / Assert
    with pytest.raises(integrator.NeumoniaError):
        integrator.analyze_upload("rx.png", data, force_demo=True)


def test_analyze_upload_rejects_unsupported_extension() -> None:
    # Arrange
    data = _png_bytes()
    # Act / Assert
    with pytest.raises(integrator.NeumoniaError):
        integrator.analyze_upload("documento.txt", data, force_demo=True)


def test_build_report_pdf_returns_valid_pdf() -> None:
    # Arrange
    result = integrator.analyze_upload("rx.png", _png_bytes(), force_demo=True)
    patient = {"nombre": "Paciente <Prueba> & Cía", "documento": "123", "edad": "40",
               "sexo": "Femenino", "observaciones": "Tos"}
    # Act
    pdf = integrator.build_report_pdf(patient, result)
    # Assert
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")


def test_build_report_pdf_accepts_empty_patient_data() -> None:
    # Arrange
    result = integrator.analyze_upload("rx.png", _png_bytes(), force_demo=True)
    # Act
    pdf = integrator.build_report_pdf({}, result)
    # Assert
    assert pdf.startswith(b"%PDF")


def test_upload_extensions_have_no_dot() -> None:
    # Act
    extensions = integrator.upload_extensions()
    # Assert
    assert "dcm" in extensions and "jpg" in extensions and all(not e.startswith(".") for e in extensions)


def test_disclaimer_mentions_ai_and_health_professional() -> None:
    # Act
    text = integrator.AI_DISCLAIMER.lower()
    # Assert
    assert "inteligencia artificial" in text and "profesional de la salud" in text
