"""Pruebas de ayudantes de GUI sin abrir Tkinter (JPS-003, JPS-007, JPS-014)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from neumonia import gui


class FakeText:
    """Doble mínimo de un widget Text."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, object]] = []

    def delete(self, start, end) -> None:  # noqa: ANN001
        self.calls.append((start, end))


def test_resample_filter_is_available() -> None:
    assert gui.resample_filter() is not None


def test_resize_for_display_returns_requested_size() -> None:
    result = gui.resize_for_display(Image.new("RGB", (10, 10), "white"), (4, 4))
    assert result.size == (4, 4)


def test_format_probability_uses_two_decimals() -> None:
    assert gui.format_probability(91.2) == "91.20%"


def test_clear_text_uses_valid_text_index() -> None:
    widget = FakeText()
    gui.clear_text(widget)
    assert widget.calls == [("1.0", "end")]


def test_csv_location_uses_configured_directory(
    monkeypatch, tmp_path: Path  # noqa: ANN001
) -> None:
    monkeypatch.setenv("NEUMONIA_OUTPUT_DIR", str(tmp_path))
    assert gui.csv_location() == tmp_path / "historial.csv"


def test_csv_location_accepts_explicit_directory(tmp_path: Path) -> None:
    assert gui.csv_location(tmp_path) == tmp_path / "historial.csv"


def test_app_exposes_expected_handlers() -> None:
    for name in ("run", "load_img_file", "run_model", "save_results_csv", "create_pdf", "delete"):
        assert callable(getattr(gui.App, name))


def test_display_size_constant() -> None:
    assert gui.DISPLAY_SIZE == (250, 250)
