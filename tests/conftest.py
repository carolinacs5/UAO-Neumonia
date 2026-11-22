"""Fixtures compartidas: ninguna prueba necesita GUI, red, GPU ni modelo real."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

_ENV_KEYS = (
    "DEMO",
    "IMAGE_SIZE",
    "CLAHE_CLIP_LIMIT",
    "HEATMAP_TRANSPARENCY",
    "MODEL_PATH",
    "CSV_PATH",
    "OUTPUT_DIR",
    "CONV_LAYER",
)


class FakeModel:
    """Modelo de prueba con salida fija y contador de llamadas."""

    def __init__(self, output: object | None = None, *, is_demo: bool = False) -> None:
        self.output = (
            np.array(output, dtype=np.float64)
            if output is not None
            else np.array([[0.1, 0.7, 0.2]])
        )
        self.is_demo = is_demo
        self.calls = 0
        self.batches: list[object] = []

    def predict(self, batch: object) -> np.ndarray:
        self.calls += 1
        self.batches.append(batch)
        return self.output


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cada prueba parte de un entorno de configuración predecible."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(f"NEUMONIA_{key}", raising=False)


@pytest.fixture
def sample_gray() -> np.ndarray:
    """Imagen en escala de grises de 8x8."""
    return np.arange(64, dtype=np.uint8).reshape(8, 8)


@pytest.fixture
def sample_bgr() -> np.ndarray:
    """Imagen BGR pequeña y determinista."""
    array = np.zeros((6, 6, 3), dtype=np.uint8)
    array[:, :, 0] = 10
    array[:, :, 1] = 20
    array[:, :, 2] = 30
    return array


@pytest.fixture
def fake_model() -> FakeModel:
    """Modelo falso con tres clases."""
    return FakeModel()


@pytest.fixture
def fake_cv2(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Doble de OpenCV para probar las rutas que usan la librería nativa."""
    module = types.SimpleNamespace()
    module.INTER_AREA = 3
    module.COLORMAP_JET = 2

    def resize(source, size, interpolation=None):  # noqa: ANN001, ARG001
        return np.zeros((size[1], size[0]) + source.shape[2:], dtype=source.dtype)

    def create_clahe(clipLimit, tileGridSize):  # noqa: ANN001, ARG001
        return types.SimpleNamespace(
            apply=lambda values: np.clip(values.astype(np.int16) + 10, 0, 255).astype(np.uint8)
        )

    def apply_color_map(values, colormap):  # noqa: ANN001, ARG001
        return np.stack((values, values, values), axis=-1)

    module.resize = resize
    module.createCLAHE = create_clahe
    module.applyColorMap = apply_color_map
    monkeypatch.setitem(sys.modules, "cv2", module)
    return module
