"""Pruebas de errores de dominio accionables."""

from __future__ import annotations

import pytest

from neumonia import errors


def test_base_error_message() -> None:
    assert str(errors.NeumoniaError("falló")) == "falló"


def test_base_error_includes_detail() -> None:
    error = errors.NeumoniaError("falló", "ruta: /tmp/x")
    assert "falló" in str(error) and "/tmp/x" in str(error)
    assert error.detail == "ruta: /tmp/x"


def test_dependency_missing_mentions_dependency() -> None:
    assert "opencv" in str(errors.DependencyMissingError("opencv"))


def test_dependency_missing_mentions_feature() -> None:
    assert "Grad-CAM" in str(errors.DependencyMissingError("tensorflow", "Grad-CAM"))


def test_model_unavailable_suggests_demo() -> None:
    assert "--demo" in str(errors.ModelUnavailableError())


def test_model_unavailable_includes_path() -> None:
    assert "modelo.h5" in str(errors.ModelUnavailableError("modelo.h5"))


def test_custom_errors_share_base() -> None:
    classes = (
        errors.ConfigurationError,
        errors.DependencyMissingError,
        errors.ImageReadError,
        errors.InvalidImageError,
        errors.UnsupportedFormatError,
        errors.ModelUnavailableError,
        errors.PredictionError,
        errors.ReportWriteError,
    )
    assert all(issubclass(kind, errors.NeumoniaError) for kind in classes)


def test_error_instances_can_be_caught_as_base() -> None:
    with pytest.raises(errors.NeumoniaError):
        raise errors.ReportWriteError("sin permisos")
