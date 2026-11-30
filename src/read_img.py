"""Lectura de imágenes DICOM y raster (JPS).

Las librerías nativas (pydicom, OpenCV) se importan dentro de las funciones
para que el módulo sea importable en entornos headless o de pruebas.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .errors import DependencyMissingError, ImageReadError, UnsupportedFormatError
from .preprocess_img import normalize_to_uint8

_DICOM_EXTENSIONS = (".dcm", ".dicom")
_RASTER_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def supported_extensions() -> tuple[str, ...]:
    """Extensiones aceptadas por la herramienta."""
    return _DICOM_EXTENSIONS + _RASTER_EXTENSIONS


def file_dialog_spec() -> tuple[tuple[str, str], ...]:
    """Filtros para el diálogo de archivos de la GUI."""
    return (
        ("DICOM", "*.dcm *.dicom"),
        ("JPEG", "*.jpeg *.jpg"),
        ("PNG", "*.png"),
        ("Todos los soportados", "*" + " *".join(supported_extensions())),
    )


def extension_of(path: str | Path) -> str:
    """Devuelve la extensión normalizada en minúsculas."""
    return Path(path).suffix.lower()


def is_dicom(path: str | Path) -> bool:
    """Indica si la ruta corresponde a un archivo DICOM."""
    return extension_of(path) in _DICOM_EXTENSIONS


def is_raster(path: str | Path) -> bool:
    """Indica si la ruta corresponde a una imagen raster soportada."""
    return extension_of(path) in _RASTER_EXTENSIONS


def ensure_readable(path: str | Path) -> Path:
    """Valida que la ruta exista y sea un archivo."""
    candidate = Path(path).expanduser()
    if not candidate.exists() or not candidate.is_file():
        raise ImageReadError("El archivo de imagen no existe", f"ruta: {candidate}")
    return candidate


def to_display_image(array: object) -> Image.Image:
    """Crea una imagen PIL a partir de un arreglo BGR normalizado."""
    values = normalize_to_uint8(array)
    if values.ndim == 3 and values.shape[2] >= 3:
        values = values[:, :, ::-1][:, :, :3]
    return Image.fromarray(values)


def read_jpg_file(path: str | Path) -> tuple[np.ndarray, Image.Image]:
    """Lee una imagen raster y devuelve ``(arreglo BGR, imagen PIL)``."""
    source = ensure_readable(path)
    try:
        from PIL import Image as PILImage

        with PILImage.open(source) as opened:
            rgb = opened.convert("RGB")
            display = rgb.copy()
    except OSError as exc:
        raise ImageReadError("No se pudo decodificar la imagen", f"ruta: {source}") from exc
    array = np.asarray(display, dtype=np.uint8)[:, :, ::-1].copy()
    return array, display


def read_dicom_file(path: str | Path) -> tuple[np.ndarray, Image.Image]:
    """Lee un DICOM y devuelve ``(arreglo RGB, imagen PIL)``."""
    source = ensure_readable(path)
    try:
        import pydicom
    except ImportError as exc:
        raise DependencyMissingError("pydicom", "lectura de archivos DICOM") from exc
    try:
        pixel_array = pydicom.dcmread(str(source)).pixel_array
    except Exception as exc:  # pydicom puede lanzar errores de formato variados
        raise ImageReadError("No se pudo leer el píxel data del DICOM", f"ruta: {source}") from exc
    gray = normalize_to_uint8(pixel_array)
    if gray.ndim == 2:
        rgb = np.stack((gray, gray, gray), axis=-1)
    elif gray.ndim == 3 and gray.shape[2] >= 3:
        rgb = gray[:, :, :3]
    else:
        raise ImageReadError("Formato de píxel DICOM no soportado", f"forma: {gray.shape}")
    return rgb, Image.fromarray(rgb)


def read_image(path: str | Path) -> tuple[np.ndarray, Image.Image]:
    """Despacha la lectura según la extensión del archivo."""
    source = ensure_readable(path)
    if is_dicom(source):
        return read_dicom_file(source)
    if is_raster(source):
        return read_jpg_file(source)
    raise UnsupportedFormatError(
        "Extensión de imagen no soportada",
        f"extensión: {extension_of(source) or '(sin extensión)'}; "
        f"supported: {', '.join(supported_extensions())}",
    )
