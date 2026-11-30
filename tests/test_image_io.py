"""Pruebas de lectura de imágenes (JPS-001, JPS-010)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src import read_img as image_io
from src.errors import DependencyMissingError, ImageReadError, UnsupportedFormatError


def test_supported_extensions_include_required_formats() -> None:
    extensions = image_io.supported_extensions()
    assert {".dcm", ".jpg", ".jpeg", ".png"} <= set(extensions)


def test_file_dialog_spec_contains_dicom_and_jpeg() -> None:
    labels = {label for label, _ in image_io.file_dialog_spec()}
    assert {"DICOM", "JPEG", "PNG"} <= labels


def test_extension_of_is_lowercase() -> None:
    assert image_io.extension_of(Path("RADIOGRAFIA.DCM")) == ".dcm"


def test_is_dicom_recognizes_dicom() -> None:
    assert image_io.is_dicom("x.dcm") is True
    assert image_io.is_dicom("x.jpg") is False


def test_is_raster_recognizes_jpeg_and_png() -> None:
    assert image_io.is_raster("x.JPEG") is True
    assert image_io.is_raster("x.dcm") is False


def test_ensure_readable_accepts_existing_file(tmp_path: Path) -> None:
    target = tmp_path / "image.png"
    target.write_bytes(b"x")
    assert image_io.ensure_readable(target) == target


def test_ensure_readable_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ImageReadError, match="no existe"):
        image_io.ensure_readable(tmp_path / "nope.png")


def test_read_jpg_file_returns_bgr_and_pil(tmp_path: Path) -> None:
    target = tmp_path / "sample.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(target)
    array, preview = image_io.read_jpg_file(target)
    assert array.shape == (4, 4, 3) and isinstance(preview, Image.Image)
    assert tuple(array[0, 0]) == (30, 20, 10)


def test_read_jpg_file_rejects_corrupted_image(tmp_path: Path) -> None:
    target = tmp_path / "bad.jpg"
    target.write_bytes(b"not an image")
    with pytest.raises(ImageReadError, match="decodificar"):
        image_io.read_jpg_file(target)


def test_read_image_dispatches_raster(tmp_path: Path) -> None:
    target = tmp_path / "x.png"
    Image.new("RGB", (2, 2), "white").save(target)
    array, _ = image_io.read_image(target)
    assert array.shape == (2, 2, 3)


def test_read_image_rejects_unknown_extension(tmp_path: Path) -> None:
    target = tmp_path / "x.txt"
    target.write_text("hola", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError, match="no soportada"):
        image_io.read_image(target)


def test_read_image_dispatches_dicom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "x.dcm"
    target.write_bytes(b"dicom")
    sentinel = (np.zeros((2, 2, 3)), "preview")

    def fake_read(path: object) -> tuple[object, str]:
        assert Path(path) == target
        return sentinel

    monkeypatch.setattr(image_io, "read_dicom_file", fake_read)
    assert image_io.read_image(target) is sentinel


def test_read_dicom_file_requires_pydicom(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "x.dcm"
    target.write_bytes(b"dicom")
    monkeypatch.setitem(sys.modules, "pydicom", None)
    with pytest.raises(DependencyMissingError, match="pydicom"):
        image_io.read_dicom_file(target)
