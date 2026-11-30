"""Pruebas de la vista Streamlit sin navegador."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

_APP = str(Path(__file__).resolve().parent.parent / "src" / "ui.py")


def test_app_renders_without_exceptions() -> None:
    # Arrange / Act
    app = AppTest.from_file(_APP, default_timeout=60).run()
    # Assert
    assert not app.exception


def test_app_shows_ai_disclaimer_before_any_analysis() -> None:
    # Arrange / Act
    app = AppTest.from_file(_APP, default_timeout=60).run()
    text = " ".join(item.value for item in app.markdown).lower()
    # Assert
    assert "inteligencia artificial" in text and "profesional de la salud" in text


def test_app_warns_demo_mode_when_model_is_missing(monkeypatch, tmp_path) -> None:
    # Arrange
    monkeypatch.setenv("NEUMONIA_MODEL_PATH", str(tmp_path / "no_existe.h5"))
    # Act
    app = AppTest.from_file(_APP, default_timeout=60).run()
    # Assert
    assert any("NO válido para diagnóstico" in item.value for item in app.warning)
