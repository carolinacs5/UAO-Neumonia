"""Orquestación del análisis de una imagen (JPS).

Une preprocesamiento, modelo y Grad-CAM en una sola pasada de inferencia y
devuelve un resultado con metadatos explícitos sobre si es demostración o no.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .gradcam import generate_heatmap
from .model import classify_probabilities, load_model, predict_probabilities
from .preprocessing import preprocess

_DEMO_BANNER = "[MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO]"


@dataclass(frozen=True)
class Prediction:
    """Resultado inmutable de analizar una imagen."""

    label: str
    probability: float
    heatmap: np.ndarray
    demo: bool

    def as_dict(self) -> dict[str, object]:
        """Representación serializable (JSON) del resultado."""
        return {
            "label": self.label,
            "probability": round(self.probability, 2),
            "demo": self.demo,
            "heatmap_shape": list(self.heatmap.shape),
            "notice": _DEMO_BANNER if self.demo else "RESULTADO DE MODELO REAL",
        }

    def summary(self) -> str:
        """Respuesta de una línea para CLI y GUI."""
        prefix = f"{_DEMO_BANNER} " if self.demo else ""
        return f"{prefix}Clase: {self.label} | Probabilidad: {self.probability:.2f}%"


def analyze(
    array: object,
    *,
    model: object | None = None,
    demo: bool | None = None,
    generate_visual: bool = True,
    use_cv2: bool = False,
) -> Prediction:
    """Analiza una imagen y devuelve clase, probabilidad y mapa de calor."""
    demo_mode = config.is_demo_mode() if demo is None else demo
    active_model = model if model is not None else load_model(force_demo=demo_mode)
    is_demo = bool(getattr(active_model, "is_demo", False))
    batch = preprocess(array, use_cv2=use_cv2)
    probabilities = predict_probabilities(active_model, batch)
    label, probability = classify_probabilities(probabilities)
    if generate_visual:
        heatmap = generate_heatmap(array, active_model, batch=batch, use_cv2=use_cv2)
    else:
        from .gradcam import demo_heatmap

        heatmap = demo_heatmap(array) if is_demo else np.zeros((1, 1), dtype=np.uint8)
    return Prediction(label=label, probability=probability, heatmap=heatmap, demo=is_demo)


def format_prediction(prediction: Prediction) -> str:
    """Formatea el resultado para salida humana."""
    return prediction.summary()
