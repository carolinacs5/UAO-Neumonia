"""Pruebas de reportes saneados (JPS-006, JPS-011)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import report as reporting
from src.errors import ConfigurationError


def test_sanitize_cell_neutralizes_formula() -> None:
    assert reporting.sanitize_cell("=SUM(A1)") == "'=SUM(A1)"


def test_sanitize_cell_keeps_plain_text() -> None:
    assert reporting.sanitize_cell("12345678") == "12345678"


def test_patient_id_is_valid() -> None:
    assert reporting.patient_id_is_valid("12345678") is True
    assert reporting.patient_id_is_valid("a") is False


def test_normalize_patient_id_rejects_short_value() -> None:
    with pytest.raises(ConfigurationError, match="cédula"):
        reporting.normalize_patient_id("12")


def test_build_csv_row_marks_demo_mode() -> None:
    row = reporting.build_csv_row("=malo", "normal", 91.234, True)
    assert row[0] == "'=malo" and row[3] == "demo-no-clinico"
    assert row[2] == "91.23%"


def test_save_result_csv_writes_header(tmp_path: Path) -> None:
    path = reporting.save_result_csv("12345678", "normal", 90.0, demo=True, path=tmp_path / "h.csv")
    content = path.read_text(encoding="utf-8")
    assert content.splitlines()[0] == "cedula,clase,probabilidad,modo"
    assert "demo-no-clinico" in content


def test_save_result_csv_appends_without_duplicate_header(tmp_path: Path) -> None:
    path = tmp_path / "h.csv"
    reporting.save_result_csv("12345678", "normal", 90.0, demo=False, path=path)
    reporting.save_result_csv("87654321", "viral", 80.0, demo=False, path=path)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3


def test_read_results_csv_returns_rows(tmp_path: Path) -> None:
    path = tmp_path / "h.csv"
    reporting.save_result_csv("12345678", "normal", 90.0, demo=False, path=path)
    rows = reporting.read_results_csv(path)
    assert rows[0]["cedula"] == "12345678" and rows[0]["clase"] == "normal"


def test_read_results_csv_missing_file_returns_empty(tmp_path: Path) -> None:
    assert reporting.read_results_csv(tmp_path / "nope.csv") == []
