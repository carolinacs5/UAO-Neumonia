"""Pruebas de preprocesamiento sin OpenCV (JPS-003, JPS-008)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from neumonia import preprocessing as pp
from neumonia.errors import InvalidImageError


def test_as_array_converts_lists() -> None:
    assert isinstance(pp.as_array([[1, 2], [3, 4]]), np.ndarray)


def test_as_array_rejects_empty_input() -> None:
    with pytest.raises(InvalidImageError, match="vacío"):
        pp.as_array(np.array([]))


def test_normalize_size_accepts_integer() -> None:
    assert pp.normalize_size(32) == (32, 32)


def test_normalize_size_accepts_pair() -> None:
    assert pp.normalize_size((16, 8)) == (16, 8)


def test_normalize_size_rejects_zero() -> None:
    with pytest.raises(InvalidImageError, match="positivas"):
        pp.normalize_size(0)


def test_normalize_to_uint8_scales_peak() -> None:
    result = pp.normalize_to_uint8(np.array([[0, 5, 10]], dtype=np.float32))
    assert result.tolist() == [[0, 127, 255]]


def test_normalize_to_uint8_handles_all_zero() -> None:
    result = pp.normalize_to_uint8(np.zeros((2, 2)))
    assert not result.any() and result.dtype == np.uint8


def test_normalize_to_uint8_discards_negatives() -> None:
    result = pp.normalize_to_uint8(np.array([-5, 10]))
    assert result[0] == 0 and result[1] == 255


def test_normalize_to_uint8_handles_non_finite() -> None:
    result = pp.normalize_to_uint8(np.array([np.nan, np.inf, 4.0]))
    assert np.isfinite(result).all() and result[-1] == 255


def test_resize_nearest_produces_requested_shape(sample_gray: np.ndarray) -> None:
    assert pp.resize_nearest(sample_gray, (4, 4)).shape == (4, 4)


def test_resize_nearest_preserves_channels(sample_bgr: np.ndarray) -> None:
    assert pp.resize_nearest(sample_bgr, 3).shape == (3, 3, 3)


def test_resize_nearest_rejects_4d() -> None:
    with pytest.raises(InvalidImageError, match="2 o 3 dimensiones"):
        pp.resize_nearest(np.zeros((2, 2, 2, 2)))


def test_to_grayscale_keeps_2d(sample_gray: np.ndarray) -> None:
    gray = pp.to_grayscale(sample_gray)
    assert gray.shape == (8, 8) and gray[0, 1] == 1.0


def test_to_grayscale_uses_bgr_luminance(sample_bgr: np.ndarray) -> None:
    assert pp.to_grayscale(sample_bgr)[0, 0] == pytest.approx(21.85, rel=1e-4)


def test_to_grayscale_drops_alpha_channel() -> None:
    rgba = np.full((2, 2, 4), 30, dtype=np.uint8)
    assert pp.to_grayscale(rgba).shape == (2, 2)


def test_apply_clahe_without_cv2_returns_float_copy(sample_gray: np.ndarray) -> None:
    result = pp.apply_clahe(sample_gray, use_cv2=False)
    assert result.dtype == np.float32 and np.array_equal(result, sample_gray)
    assert result is not sample_gray


def test_resize_image_uses_injected_cv2(sample_gray: np.ndarray, fake_cv2) -> None:
    result = pp.resize_image(sample_gray, (5, 7), use_cv2=True)
    assert result.shape == (7, 5) and sys.modules["cv2"] is fake_cv2


def test_preprocess_returns_normalized_batch(sample_gray: np.ndarray) -> None:
    batch = pp.preprocess(sample_gray, size=8, use_cv2=False)
    assert batch.shape == (1, 8, 8, 1)
    assert batch.dtype == np.float32
    assert 0.0 <= float(batch.min()) <= float(batch.max()) <= 1.0


def test_preprocess_can_omit_batch_axis(sample_gray: np.ndarray) -> None:
    assert pp.preprocess(sample_gray, size=8, add_batch=False).shape == (8, 8, 1)
