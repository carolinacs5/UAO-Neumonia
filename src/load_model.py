"""Carga del modelo y clasificación (JPS).

El modelo real es opcional y de carga diferida. Cuando no está disponible se
puede solicitar explícitamente un :class:`DemoModel`, cuyas salidas están
marcadas como no clínicas en todo el pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import config
from .errors import DependencyMissingError, ModelUnavailableError, PredictionError


class DemoModel:
    """Modelo determinista **solo para demostración**; nunca para diagnóstico.

    Genera tres puntajes estables a partir de la intensidad media del batch,
    de modo que el CLI pueda ejecutarse sin TensorFlow ni archivo de pesos.
    """

    is_demo = True
    name = "demo-no-clinico"

    def __init__(self, offset: float = 0.0) -> None:
        self.offset = float(offset)

    def predict(self, batch: object) -> np.ndarray:
        """Devuelve un vector de probabilidades de forma ``(1, 3)``."""
        values = np.asarray(batch, dtype=np.float32)
        if values.size == 0:
            raise PredictionError("El batch de demostración está vacío")
        mean = float(values.mean()) + self.offset
        scores = np.array([0.20, 0.60, 0.20], dtype=np.float64)
        scores[int(mean * 10) % len(scores)] += 0.60
        scores /= scores.sum()
        return scores.reshape(1, -1)


def load_model(
    path: str | Path | None = None,
    *,
    loader: Callable[[str], object] | None = None,
    force_demo: bool | None = None,
) -> object:
    """Carga el modelo real o devuelve el modelo de demostración.

    Args:
        path: Ruta alternativa a ``config.model_path()``.
        loader: Función inyectable para pruebas (recibe la ruta como texto).
        force_demo: ``True`` fuerza demo; ``None`` respeta la variable de entorno.
    """
    demo = config.is_demo_mode() if force_demo is None else force_demo
    if demo:
        return DemoModel()
    model_file = Path(path).expanduser() if path is not None else config.model_path()
    if not model_file.is_file():
        raise ModelUnavailableError(str(model_file))
    if loader is not None:
        return loader(str(model_file))
    try:
        from tensorflow.keras.models import load_model as keras_load_model
    except ImportError as exc:
        raise DependencyMissingError(
            "tensorflow", "carga del modelo entrenado"
        ) from exc
    return keras_load_model(str(model_file), compile=False)


def predict_probabilities(model: object, batch: object) -> np.ndarray:
    """Obtiene y valida una matriz ``(1, n_clases)`` de probabilidades."""
    predict = getattr(model, "predict", None)
    if not callable(predict):
        raise PredictionError("El modelo cargado no expone un método predict()")
    try:
        output = np.asarray(predict(batch), dtype=np.float64)
    except Exception as exc:
        raise PredictionError("El modelo falló al predecir", str(exc)) from exc
    if output.ndim == 1:
        output = output.reshape(1, -1)
    if output.ndim != 2 or output.shape[0] < 1:
        raise PredictionError(
            "Salida de predict inesperada", f"forma recibida: {output.shape}"
        )
    output = output[:1]
    expected = len(config.CLASS_LABELS)
    if output.shape[1] != expected:
        raise PredictionError(
            f"El modelo debe devolver {expected} clases", f"recibió {output.shape[1]}"
        )
    if not np.all(np.isfinite(output)):
        raise PredictionError("El modelo devolvió valores no finitos")
    output = np.clip(output, 0.0, None)
    total = float(output.sum())
    if total <= 0.0:
        raise PredictionError("El modelo devolvió probabilidades todas en cero")
    return output / total


def classify_probabilities(probabilities: object) -> tuple[str, float]:
    """Devuelve ``(etiqueta, porcentaje)`` para la clase de mayor probabilidad."""
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1:
        raise PredictionError("Se esperaba una matriz de probabilidades")
    index = int(np.argmax(values[0]))
    label = config.label_for_index(index)
    return label, float(values[0, index] * 100.0)


def predict_label(model: object, batch: object) -> tuple[str, float, np.ndarray]:
    """Conveniencia: probabilidades, etiqueta y porcentaje en una sola pasada."""
    probabilities = predict_probabilities(model, batch)
    label, percentage = classify_probabilities(probabilities)
    return label, percentage, probabilities
