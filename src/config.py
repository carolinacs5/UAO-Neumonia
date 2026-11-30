"""Configuración centralizada de UAO-Neumonia (JPS).

Toda ruta, umbral, etiqueta y nombre de modelo se resuelve aquí. Las variables
de entorno usan el prefijo ``NEUMONIA_`` y permiten operar sin editar código.
"""

from __future__ import annotations

import os
from pathlib import Path

from .errors import ConfigurationError

ENV_PREFIX = "NEUMONIA_"

CLASS_LABELS: tuple[str, ...] = ("bacteriana", "normal", "viral")
# Paleta y tipografías de la interfaz y del informe: cambie los colores aquí.
PALETTE: dict[str, str] = {
    "primary": "#6C2BD9",
    "primary_dark": "#4B1D9A",
    "accent": "#00B8D9",
    "background": "#F6F3FF",
    "text": "#1E1B33",
    "normal": "#00A86B",
    "normal_bg": "#E3FBF1",
    "bacteriana": "#E5173F",
    "bacteriana_bg": "#FFE8EC",
    "viral": "#F57C00",
    "viral_bg": "#FFF0DC",
    "warning": "#E08A00",
    "warning_bg": "#FFF4E5",
}
FONTS: dict[str, str] = {"heading": "Poppins", "body": "Nunito Sans"}
DEFAULT_PATIENTS_FILENAME = "pacientes.csv"

DISPLAY_LABELS: dict[str, str] = {
    "bacteriana": "Neumonía bacteriana",
    "normal": "Sin hallazgos de neumonía (normal)",
    "viral": "Neumonía viral",
}
AI_DISCLAIMER = (
    "Este resultado fue generado mediante inteligencia artificial y es solo una "
    "herramienta de apoyo. No constituye un diagnóstico médico. La determinación "
    "diagnóstica y la conducta clínica deben ser realizadas por un profesional de la salud."
)
LOW_CONFIDENCE_THRESHOLD = 60.0
DEFAULT_IMAGE_SIZE = 512
DEFAULT_CLAHE_CLIP_LIMIT = 2.0
DEFAULT_CLAHE_TILE_GRID = (4, 4)
DEFAULT_HEATMAP_TRANSPARENCY = 0.6
DEFAULT_MODEL_DIR = "Model"
DEFAULT_MODEL_FILENAME = "conv_MLP_84.h5"
DEFAULT_CSV_FILENAME = "historial.csv"
DEFAULT_CONV_LAYER = "conv10_thisone"

_TRUE_VALUES = frozenset({"1", "true", "t", "yes", "y", "on", "si", "sí"})
_FALSE_VALUES = frozenset({"0", "false", "f", "no", "n", "off"})


def env_name(key: str) -> str:
    """Devuelve el nombre de variable de entorno para una clave corta."""
    return f"{ENV_PREFIX}{key.upper()}"


def get_env(key: str, default: str = "") -> str:
    """Lee una variable de entorno con el prefijo del proyecto."""
    return os.environ.get(env_name(key), default)


def get_int_env(key: str, default: int) -> int:
    """Lee un entero de entorno o falla con :class:`ConfigurationError`."""
    raw = os.environ.get(env_name(key))
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"La variable {env_name(key)} debe ser un entero", f"valor recibido: {raw!r}"
        ) from exc


def get_float_env(key: str, default: float) -> float:
    """Lee un float de entorno o falla con :class:`ConfigurationError`."""
    raw = os.environ.get(env_name(key))
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"La variable {env_name(key)} debe ser un número", f"valor recibido: {raw!r}"
        ) from exc


def get_bool_env(key: str, default: bool = False) -> bool:
    """Interpreta un booleano de entorno (1/true/si/on o 0/false/no/off)."""
    raw = os.environ.get(env_name(key))
    if raw is None or raw == "":
        return default
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ConfigurationError(
        f"La variable {env_name(key)} debe ser booleana", f"valor recibido: {raw!r}"
    )


def image_size() -> int:
    """Tamaño lateral de la imagen de entrada."""
    size = get_int_env("IMAGE_SIZE", DEFAULT_IMAGE_SIZE)
    if size <= 0:
        raise ConfigurationError("NEUMONIA_IMAGE_SIZE debe ser positivo", f"valor: {size}")
    return size


def clahe_settings() -> tuple[float, tuple[int, int]]:
    """Devuelve ``(clip_limit, tile_grid_size)`` para ecualización CLAHE."""
    clip = get_float_env("CLAHE_CLIP_LIMIT", DEFAULT_CLAHE_CLIP_LIMIT)
    if clip <= 0:
        raise ConfigurationError(
            "NEUMONIA_CLAHE_CLIP_LIMIT debe ser positivo", f"valor: {clip}"
        )
    return clip, DEFAULT_CLAHE_TILE_GRID


def heatmap_transparency() -> float:
    """Peso del mapa de calor al superponerlo (0.0 a 1.0)."""
    value = get_float_env("HEATMAP_TRANSPARENCY", DEFAULT_HEATMAP_TRANSPARENCY)
    if not 0.0 <= value <= 1.0:
        raise ConfigurationError(
            "NEUMONIA_HEATMAP_TRANSPARENCY debe estar entre 0 y 1", f"valor: {value}"
        )
    return value


def output_dir() -> Path:
    """Directorio donde se guardan CSV y PDF generados por la persona usuaria."""
    return Path(get_env("OUTPUT_DIR", ".")).expanduser()


def model_path() -> Path:
    """Ruta del modelo entrenado; por defecto junto al directorio de trabajo."""
    configured = get_env("MODEL_PATH")
    return Path(configured).expanduser() if configured else Path.cwd() / DEFAULT_MODEL_DIR / DEFAULT_MODEL_FILENAME


def patients_path() -> Path:
    """Ruta de la base de pacientes (CSV); por defecto ``data/pacientes.csv``."""
    configured = get_env("PATIENTS_PATH")
    return Path(configured).expanduser() if configured else Path.cwd() / "data" / DEFAULT_PATIENTS_FILENAME


def csv_path() -> Path:
    """Ruta por defecto del historial CSV."""
    configured = get_env("CSV_PATH")
    return Path(configured).expanduser() if configured else output_dir() / DEFAULT_CSV_FILENAME


def conv_layer_name() -> str:
    """Nombre de la capa convolucional usada por Grad-CAM."""
    return get_env("CONV_LAYER", DEFAULT_CONV_LAYER)


def is_demo_mode() -> bool:
    """Indica si el entorno fuerza el modo demostración (nunca clínico)."""
    return get_bool_env("DEMO", False)


def display_label(label: str) -> str:
    """Nombre legible de una clase para la interfaz y el informe."""
    return DISPLAY_LABELS.get(str(label), str(label))


def label_for_index(index: int) -> str:
    """Devuelve la etiqueta asociada a un índice de clase."""
    try:
        return CLASS_LABELS[int(index)]
    except (IndexError, ValueError, TypeError) as exc:
        raise ConfigurationError(
            f"Índice de clase fuera de rango: {index!r}",
            f"clases válidas: {CLASS_LABELS}",
        ) from exc


def index_for_label(label: str) -> int:
    """Devuelve el índice de una etiqueta de clase válida."""
    try:
        return CLASS_LABELS.index(str(label))
    except ValueError as exc:
        raise ConfigurationError(
            f"Etiqueta de clase desconocida: {label!r}", f"clases válidas: {CLASS_LABELS}"
        ) from exc


def validate_label(label: str) -> str:
    """Valida y devuelve una etiqueta de clase."""
    index_for_label(label)
    return str(label)


def settings_snapshot() -> dict[str, object]:
    """Devuelve la configuración efectiva, útil para trazabilidad del CLI."""
    return {
        "image_size": image_size(),
        "clahe_clip_limit": clahe_settings()[0],
        "clahe_tile_grid": list(clahe_settings()[1]),
        "heatmap_transparency": heatmap_transparency(),
        "conv_layer": conv_layer_name(),
        "model_path": str(model_path()),
        "csv_path": str(csv_path()),
        "demo_mode": is_demo_mode(),
        "labels": list(CLASS_LABELS),
    }
