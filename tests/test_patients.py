"""Pruebas de la base de pacientes (AAA)."""

from __future__ import annotations

import pytest

from src import patients
from src.errors import ReportWriteError


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "pacientes.csv"
    path.write_text(
        "documento,nombre,edad,sexo,observaciones\n"
        "1,Zoe Vega,30,Femenino,Asma\n"
        "2,Ana Ruiz,64,Masculino,\n",
        encoding="utf-8-sig",
    )
    return path


def test_load_patients_returns_sorted_by_name(csv_file) -> None:
    # Act
    result = patients.load_patients(csv_file)
    # Assert
    assert [p.nombre for p in result] == ["Ana Ruiz", "Zoe Vega"]


def test_load_patients_returns_empty_when_file_is_missing(tmp_path) -> None:
    # Act / Assert
    assert patients.load_patients(tmp_path / "no_existe.csv") == []


def test_search_patients_matches_name_or_document(csv_file) -> None:
    # Act
    by_name = patients.search_patients("zoe", csv_file)
    by_doc = patients.search_patients("2", csv_file)
    # Assert
    assert [p.documento for p in by_name] == ["1"]
    assert [p.nombre for p in by_doc] == ["Ana Ruiz"]


def test_find_by_label_returns_the_patient(csv_file) -> None:
    # Act
    found = patients.find_by_label("Zoe Vega — 1", csv_file)
    # Assert
    assert found is not None and found.edad == "30" and found.observaciones == "Asma"


def test_save_patient_adds_new_record(csv_file) -> None:
    # Act
    patients.save_patient({"nombre": "Luis Mora", "documento": "3", "edad": "10"}, csv_file)
    # Assert
    assert len(patients.load_patients(csv_file)) == 3


def test_save_patient_updates_existing_document(csv_file) -> None:
    # Act
    patients.save_patient({"nombre": "Zoe Vega", "documento": "1", "edad": "31"}, csv_file)
    # Assert
    updated = patients.find_by_label("Zoe Vega — 1", csv_file)
    assert updated is not None and updated.edad == "31" and len(patients.load_patients(csv_file)) == 2


def test_save_patient_requires_name_and_document(csv_file) -> None:
    # Act / Assert
    with pytest.raises(ReportWriteError):
        patients.save_patient({"nombre": "", "documento": "9"}, csv_file)


def test_save_patient_neutralizes_spreadsheet_formulas(csv_file) -> None:
    # Act
    saved = patients.save_patient({"nombre": "=CMD()", "documento": "7"}, csv_file)
    # Assert
    assert not saved.nombre.startswith("=")


def test_sample_database_has_fictional_patients() -> None:
    # Act
    sample = patients.load_patients("data/pacientes.csv")
    # Assert
    assert len(sample) >= 10 and all(p.documento.startswith("10000000") for p in sample)
