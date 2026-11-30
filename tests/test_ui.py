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


def test_selecting_a_patient_autofills_the_other_fields(monkeypatch, tmp_path) -> None:
    # Arrange
    csv_path = tmp_path / "pacientes.csv"
    csv_path.write_text(
        "documento,nombre,edad,sexo,observaciones\n77,Test Paciente,45,Femenino,Asma\n",
        encoding="utf-8-sig",
    )
    monkeypatch.setenv("NEUMONIA_PATIENTS_PATH", str(csv_path))
    app = AppTest.from_file(_APP, default_timeout=60).run()
    # Act
    app.selectbox(key="p_select").select("Test Paciente — 77").run()
    # Assert
    assert app.text_input(key="p_nombre").value == "Test Paciente"
    assert app.text_input(key="p_doc").value == "77"
    assert app.number_input(key="p_edad").value == 45
    assert app.selectbox(key="p_sexo").value == "Femenino"
    assert app.text_area(key="p_notas").value == "Asma"


def test_save_button_persists_a_new_patient(monkeypatch, tmp_path) -> None:
    # Arrange
    csv_path = tmp_path / "pacientes.csv"
    monkeypatch.setenv("NEUMONIA_PATIENTS_PATH", str(csv_path))
    app = AppTest.from_file(_APP, default_timeout=60).run()
    app.text_input(key="p_nombre").set_value("Nuevo Paciente")
    app.text_input(key="p_doc").set_value("555").run()
    # Act
    app.button[0].click().run()
    # Assert
    assert "Nuevo Paciente" in csv_path.read_text(encoding="utf-8-sig")
