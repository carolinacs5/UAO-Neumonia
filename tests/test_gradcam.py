"""Pruebas de Grad-CAM y superposición (JPS-007, JPS-008)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from src import grad_cam as gradcam
from src.errors import DependencyMissingError, InvalidImageError


def test_heatmap_from_arrays_normalizes_to_one() -> None:
    result = gradcam.heatmap_from_arrays(np.ones((2, 2, 2)), np.array([1.0, 2.0]))
    assert result.shape == (2, 2) and np.allclose(result, 1.0)


def test_heatmap_from_arrays_guards_zero_peak() -> None:
    result = gradcam.heatmap_from_arrays(np.zeros((3, 3, 2)), np.zeros(2))
    assert np.isfinite(result).all() and not result.any()


def test_heatmap_rejects_mismatched_channels() -> None:
    with pytest.raises(InvalidImageError, match="canales"):
        gradcam.heatmap_from_arrays(np.ones((2, 2, 3)), np.ones(2))


def test_heatmap_rejects_2d_activations() -> None:
    with pytest.raises(InvalidImageError, match="alto, ancho, canales"):
        gradcam.heatmap_from_arrays(np.ones((2, 2)), np.ones(2))


def test_demo_heatmap_has_bounded_shape(sample_bgr: np.ndarray) -> None:
    result = gradcam.demo_heatmap(sample_bgr)
    assert result.shape == (6, 6) and result.max() == pytest.approx(1.0)


def test_demo_heatmap_is_deterministic(sample_bgr: np.ndarray) -> None:
    assert np.array_equal(gradcam.demo_heatmap(sample_bgr), gradcam.demo_heatmap(sample_bgr))


def test_colorize_heatmap_without_cv2_returns_bgr(sample_gray: np.ndarray) -> None:
    result = gradcam.colorize_heatmap(sample_gray / 255.0, use_cv2=False)
    assert result.shape == (8, 8, 3) and result.dtype == np.uint8


def test_colorize_heatmap_clips_out_of_range() -> None:
    result = gradcam.colorize_heatmap(np.array([[-1.0, 2.0]]), use_cv2=False)
    assert result.shape == (1, 2, 3) and result.max() <= 255


def test_colorize_heatmap_uses_injected_cv2(sample_gray: np.ndarray, fake_cv2) -> None:
    result = gradcam.colorize_heatmap(sample_gray, use_cv2=True)
    assert sys.modules["cv2"] is fake_cv2 and result.shape == (8, 8, 3)


def test_overlay_heatmap_returns_rgb_uint8(sample_bgr: np.ndarray) -> None:
    result = gradcam.overlay_heatmap(sample_bgr, gradcam.demo_heatmap(sample_bgr))
    assert result.shape == (6, 6, 3) and result.dtype == np.uint8


def test_overlay_heatmap_zero_transparency_keeps_image() -> None:
    image = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    result = gradcam.overlay_heatmap(image, np.ones((1, 2)), transparency=0.0)
    assert np.array_equal(result, image)


def test_overlay_heatmap_rejects_invalid_alpha(sample_bgr: np.ndarray) -> None:
    with pytest.raises(InvalidImageError, match="transparencia"):
        gradcam.overlay_heatmap(sample_bgr, np.ones((6, 6)), transparency=2.0)


def test_overlay_heatmap_resizes_heatmap(sample_bgr: np.ndarray) -> None:
    result = gradcam.overlay_heatmap(sample_bgr, np.ones((2, 2)))
    assert result.shape == sample_bgr.shape


def test_generate_heatmap_uses_demo_path(sample_bgr: np.ndarray) -> None:
    result = gradcam.generate_heatmap(sample_bgr, model=type("M", (), {"is_demo": True})())
    assert result.shape == (6, 6, 3)


def test_compute_real_gradcam_requires_tensorflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    with pytest.raises(DependencyMissingError, match="tensorflow"):
        gradcam.compute_real_gradcam(object(), np.zeros((1, 2, 2, 1)))


def test_compute_real_gradcam_with_tiny_keras_model() -> None:
    tf = pytest.importorskip("tensorflow")
    inputs = tf.keras.Input((16, 16, 1))
    x = tf.keras.layers.Conv2D(4, 3, activation="relu", name="conv10_thisone")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(3, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    batch = np.random.default_rng(0).random((1, 16, 16, 1)).astype("float32")
    heatmap = gradcam.compute_real_gradcam(model, batch)
    assert heatmap.shape == (14, 14)
    assert 0.0 <= float(heatmap.min()) and float(heatmap.max()) <= 1.0


def test_overlay_heatmap_hot_zone_is_red_in_rgb() -> None:
    # Arrange: imagen negra y un punto de máxima activación en el centro
    image = np.zeros((40, 40, 3), dtype=np.uint8)
    heat = np.zeros((40, 40), dtype=np.float32)
    heat[18:22, 18:22] = 1.0
    # Act
    result = gradcam.overlay_heatmap(image, heat, transparency=1.0)
    # Assert: JET en RGB -> activación máxima es rojo (R > B)
    center = result[20, 20]
    assert center[0] > center[2]
