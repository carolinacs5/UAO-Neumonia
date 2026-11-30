"""Pruebas de la vista Streamlit (sin navegador)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

_APP = str(Path(__file__).resolve().parent.parent / "src" / "neumonia" / "web.py")


class _FakeUpload:
    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    pixels = np.random.default_rng(1).integers(0, 255, (64, 64), dtype=np.uint8)
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def test_app_warns_in_demo_mode_without_model(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NEUMONIA_MODEL_PATH", str(tmp_path / "no_existe.h5"))
    app = AppTest.from_file(_APP, default_timeout=60).run()
    assert not app.exception
    assert any("NO válido para diagnóstico" in item.value for item in app.warning)


def test_app_shows_title() -> None:
    app = AppTest.from_file(_APP, default_timeout=60).run()
    assert not app.exception
    assert "Detector de neumonía" in app.title[0].value


def test_run_analysis_demo_returns_prediction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUMONIA_DEMO", "true")
    from neumonia import web

    display, result = web.run_analysis(_FakeUpload("rx.png", _png_bytes()), demo=True)
    assert display.size == (64, 64)
    assert result.demo is True
    assert result.label in ("bacteriana", "normal", "viral")


def test_run_analysis_rejects_corrupt_image() -> None:
    from neumonia import web
    from neumonia.errors import NeumoniaError

    with pytest.raises(NeumoniaError):
        web.run_analysis(_FakeUpload("rx.png", b"no-es-imagen"), demo=True)
