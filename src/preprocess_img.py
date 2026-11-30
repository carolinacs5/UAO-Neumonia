"""Preprocesamiento de imágenes radiográficas (JPS).

Las operaciones básicas se implementan con NumPy para que el pipeline sea
importable y comprobable sin OpenCV. Si OpenCV está disponible se usa para
redimensionar y aplicar CLAHE; en caso contrario se degrada de forma explícita.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import config
from .errors import InvalidImageError

_BGR_LUMINANCE = np.array([0.114, 0.587, 0.299], dtype=np.float32)


def as_array(value: object, name: str = "image") -> np.ndarray:
    """Convierte una entrada a arreglo NumPy no vacío."""
    array = value if isinstance(value, np.ndarray) else np.asarray(value)
    if array.size == 0:
        raise InvalidImageError(f"{name} no puede estar vacío")
    return array


def normalize_size(size: int | Sequence[int]) -> tuple[int, int]:
    """Normaliza ``size`` a ``(ancho, alto)`` siguiendo la convención de OpenCV."""
    if isinstance(size, int):
        width = height = size
    elif isinstance(size, Sequence) and len(size) == 2:
        width, height = int(size[0]), int(size[1])
    else:
        raise InvalidImageError("size debe ser un entero o una pareja (ancho, alto)")
    if width <= 0 or height <= 0:
        raise InvalidImageError("Las dimensiones de la imagen deben ser positivas")
    return width, height


def normalize_to_uint8(array: object) -> np.ndarray:
    """Escala valores finitos al rango ``[0, 255]`` con guardia de máximo cero."""
    values = as_array(array).astype(np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    values = np.maximum(values, 0.0)
    peak = float(values.max())
    if peak <= 0.0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.uint8(np.clip(values / peak * 255.0, 0, 255))


def resize_nearest(array: object, size: int | Sequence[int] = config.DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Redimensiona con vecino más cercano usando solo NumPy."""
    source = as_array(array)
    width, height = normalize_size(size)
    if source.ndim not in (2, 3):
        raise InvalidImageError("La imagen debe tener 2 o 3 dimensiones")
    if source.shape[:2] == (height, width):
        return source.copy()
    row_index = np.linspace(0, source.shape[0] - 1, height).astype(int)
    col_index = np.linspace(0, source.shape[1] - 1, width).astype(int)
    if source.ndim == 2:
        return source[row_index[:, None], col_index]
    return source[row_index[:, None], col_index, :]


def cv2_available() -> bool:
    """Indica si OpenCV puede importarse en este entorno."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return True


def resize_image(
    array: object, size: int | Sequence[int] = config.DEFAULT_IMAGE_SIZE, *, use_cv2: bool = True
) -> np.ndarray:
    """Redimensiona con OpenCV si está disponible; si no, con NumPy."""
    source = as_array(array)
    width, height = normalize_size(size)
    if use_cv2:
        try:
            import cv2
        except ImportError:
            return resize_nearest(source, (width, height))
        return cv2.resize(source, (width, height), interpolation=cv2.INTER_AREA)
    return resize_nearest(source, (width, height))


def to_grayscale(array: object) -> np.ndarray:
    """Convierte BGR/RGBA a escala de grays usando pesos de luminancia BGR."""
    source = as_array(array)
    if source.ndim == 2:
        return source.astype(np.float32, copy=True)
    if source.ndim != 3:
        raise InvalidImageError("Se esperaba una imagen 2D o 3D")
    channels = source.shape[2]
    if channels == 1:
        return source[:, :, 0].astype(np.float32, copy=True)
    if channels >= 4:
        source = source[:, :, :3]
    if source.shape[2] != 3:
        raise InvalidImageError(f"Número de canales no soportado: {channels}")
    return np.asarray(source, dtype=np.float32) @ _BGR_LUMINANCE


def apply_clahe(
    array: object, *, use_cv2: bool = True, clip_limit: float | None = None
) -> np.ndarray:
    """Aplica CLAHE si OpenCV está disponible; si no, devuelve una copia."""
    source = as_array(array)
    if source.ndim != 2:
        raise InvalidImageError("CLAHE requiere una imagen en escala de grises")
    if not use_cv2:
        return source.astype(np.float32, copy=True)
    try:
        import cv2
    except ImportError:
        return source.astype(np.float32, copy=True)
    clip = config.clahe_settings()[0] if clip_limit is None else clip_limit
    _, grid = config.clahe_settings()
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
    return clahe.apply(np.uint8(np.clip(source, 0, 255))).astype(np.float32)


def preprocess(
    array: object,
    *,
    size: int | None = None,
    use_cv2: bool = True,
    add_batch: bool = True,
) -> np.ndarray:
    """Transforma una imagen en un batch ``(1, N, N, 1)`` normalizado en ``[0, 1]``.

    Args:
        array: Imagen BGR/RGB/escala de grises.
        size: Lado de la imagen; por defecto el configurado en ``config``.
        use_cv2: Permite forzar la ruta pura NumPy en pruebas.
        add_batch: Si es ``False`` devuelve ``(N, N, 1)``.
    """
    target = config.image_size() if size is None else size
    image = normalize_to_uint8(array)
    image = resize_image(image, target, use_cv2=use_cv2)
    image = to_grayscale(image)
    image = apply_clahe(image, use_cv2=use_cv2)
    image = np.clip(image / 255.0, 0.0, 1.0).astype(np.float32)
    image = np.expand_dims(image, axis=-1)
    return np.expand_dims(image, axis=0) if add_batch else image
