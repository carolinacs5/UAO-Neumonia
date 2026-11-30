"""Comentario médico de apoyo según el hallazgo del modelo (texto orientativo, no prescriptivo)."""

from __future__ import annotations

from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class ClinicalComment:
    """Comentario estructurado para la interfaz y el informe."""

    headline: str
    interpretation: str
    recommendations: tuple[str, ...]
    alerts: tuple[str, ...]


_BASE: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "normal": (
        "Sin patrones sugestivos de neumonía",
        "El modelo no identifica patrones radiológicos asociados a neumonía bacteriana o viral en "
        "esta imagen. Un resultado normal no descarta enfermedad: la radiografía puede ser normal "
        "en fases tempranas o cuando los síntomas respiratorios tienen otra causa.",
        (
            "Correlacione con la clínica: fiebre, tos, dificultad respiratoria y saturación de oxígeno.",
            "Si los síntomas persisten o empeoran, repita la valoración médica y considere nuevos estudios.",
            "Explique al paciente los signos de alarma por los que debe consultar de nuevo.",
        ),
    ),
    "bacteriana": (
        "Patrón sugestivo de neumonía bacteriana",
        "El modelo identifica un patrón compatible con neumonía bacteriana, que suele asociarse a "
        "opacidades focales o consolidación lobar. Es un hallazgo de apoyo que debe confirmarse con la "
        "lectura de un especialista y con el cuadro clínico.",
        (
            "Valoración médica prioritaria: correlacione con fiebre, tos con expectoración, dolor "
            "torácico y signos vitales.",
            "El médico tratante definirá los exámenes complementarios (por ejemplo, hemograma y "
            "marcadores inflamatorios) según su criterio.",
            "La decisión sobre el tratamiento, incluido el uso de antibióticos, corresponde "
            "exclusivamente al médico tratante.",
            "Vigile signos de alarma: dificultad para respirar, saturación baja o deterioro del estado general.",
        ),
    ),
    "viral": (
        "Patrón sugestivo de neumonía viral",
        "El modelo identifica un patrón compatible con neumonía viral, que suele asociarse a "
        "infiltrados intersticiales o difusos, con frecuencia bilaterales. Distinguir entre causa "
        "viral y bacteriana solo con la imagen es limitado y pueden coexistir.",
        (
            "Correlacione con el cuadro clínico y el contexto epidemiológico (síntomas respiratorios, "
            "contactos, tiempo de evolución).",
            "El médico tratante decidirá las pruebas diagnósticas, el manejo de soporte y el seguimiento.",
            "Solicite lectura por un especialista para confirmar el hallazgo.",
            "Vigile signos de alarma: dificultad para respirar, saturación baja o fiebre persistente.",
        ),
    ),
}


def _age(patient: dict[str, str] | None) -> int | None:
    try:
        return int(str((patient or {}).get("edad", "")).strip())
    except ValueError:
        return None


def build_comment(
    label: str,
    probability: float,
    probabilities: dict[str, float],
    *,
    demo: bool,
    patient: dict[str, str] | None = None,
) -> ClinicalComment:
    """Construye el comentario médico de apoyo para un resultado."""
    headline, interpretation, recommendations = _BASE.get(label, _BASE["normal"])
    alerts: list[str] = []
    if demo:
        alerts.append("Resultado de demostración: no corresponde a un análisis del modelo entrenado.")
    if probability < config.LOW_CONFIDENCE_THRESHOLD:
        alerts.append(
            f"Confianza baja ({probability:.0f}%): el resultado es poco concluyente; "
            "interprételo con especial cautela."
        )
    others = sorted(((v, k) for k, v in probabilities.items() if k != label), reverse=True)
    if others and others[0][0] >= 25.0:
        value, other = others[0]
        alerts.append(
            f"El modelo también asigna una probabilidad relevante a «{config.display_label(other)}» "
            f"({value:.0f}%); la diferenciación por imagen es limitada."
        )
    age = _age(patient)
    if age is not None and (age <= 5 or age >= 65):
        alerts.append(
            "El paciente pertenece a un grupo de edad de mayor riesgo (menor de 5 años o mayor de 65): "
            "considere una valoración prioritaria."
        )
    return ClinicalComment(headline, interpretation, recommendations, tuple(alerts))
