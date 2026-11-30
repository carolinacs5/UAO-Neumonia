"""Integrador: orquesta leer → preprocesar → predecir → explicar → informar.

Es la única puerta de entrada de la interfaz (``ui.py``). La UI no conoce
TensorFlow ni el modelo: solo llama a las funciones públicas de este módulo.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from . import config
from .clinical import ClinicalComment, build_comment
from .errors import NeumoniaError
from .grad_cam import demo_heatmap, generate_heatmap
from .load_model import classify_probabilities, load_model, predict_probabilities
from .patients import Patient, find_by_label, load_patients, save_patient
from .preprocess_img import preprocess
from .read_img import read_image, supported_extensions
from .report import build_pdf_report

__all__ = [
    "AI_DISCLAIMER",
    "AnalysisResult",
    "ClinicalComment",
    "ModelStatus",
    "NeumoniaError",
    "Patient",
    "Prediction",
    "analyze",
    "analyze_upload",
    "build_report_pdf",
    "clinical_comment",
    "display_label",
    "find_patient",
    "list_patients",
    "model_status",
    "save_patient",
    "ui_theme",
    "upload_extensions",
]

AI_DISCLAIMER = config.AI_DISCLAIMER
display_label = config.display_label
_DEMO_BANNER = "[MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO]"


@dataclass(frozen=True)
class Prediction:
    """Resultado inmutable de analizar una imagen."""

    label: str
    probability: float
    heatmap: np.ndarray
    demo: bool
    probabilities: dict[str, float] = field(default_factory=dict)

    @property
    def low_confidence(self) -> bool:
        """``True`` si la clase ganadora tiene menos confianza que el umbral."""
        return self.probability < config.LOW_CONFIDENCE_THRESHOLD

    def as_dict(self) -> dict[str, object]:
        """Representación serializable (JSON) del resultado."""
        return {
            "label": self.label,
            "probability": round(self.probability, 2),
            "probabilities": {k: round(v, 2) for k, v in self.probabilities.items()},
            "demo": self.demo,
            "heatmap_shape": list(self.heatmap.shape),
            "notice": _DEMO_BANNER if self.demo else "RESULTADO DE MODELO REAL",
        }

    def summary(self) -> str:
        """Respuesta de una línea."""
        prefix = f"{_DEMO_BANNER} " if self.demo else ""
        return f"{prefix}Clase: {self.label} | Probabilidad: {self.probability:.2f}%"


@dataclass(frozen=True)
class AnalysisResult:
    """Predicción junto con la imagen original lista para mostrar."""

    prediction: Prediction
    original: Image.Image
    filename: str
    analyzed_at: datetime


@dataclass(frozen=True)
class ModelStatus:
    """Estado del modelo para informar a la interfaz."""

    available: bool
    demo: bool
    path: str


def ui_theme() -> dict[str, str]:
    """Paleta y fuentes de la interfaz (definidas en ``config.py``)."""
    return {**config.PALETTE, **{f"font_{k}": v for k, v in config.FONTS.items()}}


def list_patients() -> list[Patient]:
    """Pacientes de la base, ordenados por nombre."""
    return load_patients()


def find_patient(label: str) -> Patient | None:
    """Busca un paciente por su etiqueta ``Nombre — documento``."""
    return find_by_label(label)


def clinical_comment(result: AnalysisResult, patient: dict[str, str] | None = None) -> ClinicalComment:
    """Comentario médico de apoyo según el hallazgo (y la edad, si se conoce)."""
    prediction = result.prediction
    return build_comment(
        prediction.label,
        prediction.probability,
        prediction.probabilities,
        demo=prediction.demo,
        patient=patient,
    )


def upload_extensions() -> list[str]:
    """Extensiones aceptadas, sin punto (para el cargador de archivos)."""
    return [ext.lstrip(".") for ext in supported_extensions()]


def model_status() -> ModelStatus:
    """Indica si existe el modelo entrenado o si se trabajará en modo demostración."""
    path = config.model_path()
    available = path.is_file()
    return ModelStatus(available=available, demo=config.is_demo_mode() or not available, path=str(path))


@lru_cache(maxsize=2)
def _cached_model(demo: bool, path: str):
    """Carga el modelo una sola vez por proceso."""
    return load_model(path, force_demo=demo)


def analyze(
    array: object,
    *,
    model: object | None = None,
    demo: bool | None = None,
    generate_visual: bool = True,
    use_cv2: bool = False,
) -> Prediction:
    """Analiza una imagen y devuelve clase, probabilidades y mapa de calor."""
    demo_mode = config.is_demo_mode() if demo is None else demo
    active_model = model if model is not None else load_model(force_demo=demo_mode)
    is_demo = bool(getattr(active_model, "is_demo", False))
    batch = preprocess(array, use_cv2=use_cv2)
    probabilities = predict_probabilities(active_model, batch)
    label, probability = classify_probabilities(probabilities)
    if generate_visual:
        heatmap = generate_heatmap(array, active_model, batch=batch, use_cv2=use_cv2)
    else:
        heatmap = demo_heatmap(array) if is_demo else np.zeros((1, 1), dtype=np.uint8)
    by_class = {
        config.CLASS_LABELS[i]: float(probabilities[0, i] * 100.0)
        for i in range(len(config.CLASS_LABELS))
    }
    return Prediction(label, probability, heatmap, is_demo, by_class)


def format_prediction(prediction: Prediction) -> str:
    """Formatea el resultado para salida humana."""
    return prediction.summary()


def analyze_upload(filename: str, data: bytes, *, force_demo: bool | None = None) -> AnalysisResult:
    """Analiza un archivo cargado desde la interfaz (bytes + nombre)."""
    status = model_status()
    demo = status.demo if force_demo is None else force_demo
    suffix = Path(filename).suffix.lower() or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(data)
        temp_path = Path(handle.name)
    try:
        array, display = read_image(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)
    model = _cached_model(demo, status.path)
    prediction = analyze(array, model=model, demo=demo)
    return AnalysisResult(prediction, display, filename, datetime.now())


def build_report_pdf(patient: dict[str, str], result: AnalysisResult) -> bytes:
    """Genera el informe PDF (bytes) con datos del paciente, resultado y aviso de IA."""
    prediction = result.prediction
    comment = clinical_comment(result, patient)
    return build_pdf_report(
        patient=patient,
        label=display_label(prediction.label),
        probability=prediction.probability,
        probabilities={display_label(k): v for k, v in prediction.probabilities.items()},
        original=result.original,
        heatmap=prediction.heatmap,
        demo=prediction.demo,
        low_confidence=prediction.low_confidence,
        filename=result.filename,
        analyzed_at=result.analyzed_at,
        disclaimer=AI_DISCLAIMER,
        comment={
            "headline": comment.headline,
            "interpretation": comment.interpretation,
            "recommendations": list(comment.recommendations),
            "alerts": list(comment.alerts),
        },
        palette=config.PALETTE,
    )
