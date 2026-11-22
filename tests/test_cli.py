"""Pruebas del CLI headless y del punto de entrada legado (JPS-005, JPS-015)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neumonia import cli
from neumonia.errors import ImageReadError
from neumonia.service import Prediction


def _make_image(tmp_path: Path) -> Path:
    target = tmp_path / "radiografia.png"
    Image.new("RGB", (6, 6), (20, 40, 60)).save(target)
    return target


def test_parser_has_headless_defaults() -> None:
    args = cli.build_parser().parse_args([])
    assert args.smoke is False and args.image is None and args.demo is False


def test_parser_accepts_all_options() -> None:
    args = cli.build_parser().parse_args(
        ["-i", "x.png", "--demo", "--json", "--no-heatmap", "--save-csv", "--output-dir", "out"]
    )
    assert args.image == Path("x.png") and args.demo is True and args.json is True
    assert args.no_heatmap is True and args.save_csv is True and args.output_dir == Path("out")


def test_main_smoke_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--smoke"]) == 0
    assert "DEMOSTRACIÓN" in capsys.readouterr().out


def test_main_smoke_json_is_parseable(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--smoke", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["demo"] is True and payload["probability"] >= 0


def test_main_requires_image_or_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 2
    assert "se requiere" in capsys.readouterr().err


def test_main_analyzes_raster_in_demo_mode(tmp_path: Path) -> None:
    assert cli.main(["-i", str(_make_image(tmp_path)), "--demo"]) == 0


def test_main_json_reports_demo_label(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["-i", str(_make_image(tmp_path)), "--demo", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] in ("bacteriana", "normal", "viral")


def test_main_passes_no_heatmap_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_analyze(array, **kwargs):  # noqa: ANN001, ANN003
        captured.update(kwargs)
        return Prediction("normal", 50.0, np.zeros((1, 1, 3)), True)

    monkeypatch.setattr(cli, "analyze", fake_analyze)
    cli.main(["-i", str(_make_image(tmp_path)), "--demo", "--no-heatmap"])
    assert captured["generate_visual"] is False


def test_main_saves_csv_in_output_dir(tmp_path: Path) -> None:
    output = tmp_path / "salida"
    cli.main(["-i", str(_make_image(tmp_path)), "--demo", "--save-csv", "--output-dir", str(output)])
    assert (output / "historial.csv").exists()


def test_main_converts_domain_errors_to_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken_read(path):  # noqa: ANN001
        raise ImageReadError("imagen inválida")

    monkeypatch.setattr(cli, "read_image", broken_read)
    assert cli.main(["-i", str(_make_image(tmp_path))]) == 2
    assert "imagen inválida" in capsys.readouterr().err


def test_main_respects_demo_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, object] = {}

    def fake_analyze(array, **kwargs):  # noqa: ANN001, ANN003
        captured.update(kwargs)
        return Prediction("normal", 50.0, np.zeros((1, 1, 3)), True)

    monkeypatch.setenv("NEUMONIA_DEMO", "true")
    monkeypatch.setattr(cli, "analyze", fake_analyze)
    cli.main(["-i", str(_make_image(tmp_path))])
    assert captured["demo"] is True


def test_legacy_entry_point_runs_smoke() -> None:
    import detector_neumonia

    assert detector_neumonia.main(["--smoke"]) == 0
