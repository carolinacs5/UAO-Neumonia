"""Generación de reportes CSV y PDF (JPS).

Los archivos generados contienen datos sensibles de pacientes: se escriben
siempre en un directorio explícito y las celdas se sane contra inyección de
fórmulas en hojas de cálculo.
"""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path

from . import config
from .errors import ConfigurationError, DependencyMissingError, ReportWriteError
from .preprocess_img import normalize_to_uint8

CSV_HEADER = ("cedula", "clase", "probabilidad", "modo")
_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_cell(value: object) -> str:
    """ Neutraliza celdas que podrían interpretarse como fórmula en Excel. """
    text = str(value)
    if text.startswith(_DANGEROUS_PREFIXES):
        return "'" + text
    return text


def patient_id_is_valid(patient_id: object) -> bool:
    """Valida una cédula: 5 a 20 caracteres alfanuméricos/ separadores básicos."""
    text = str(patient_id).strip()
    return 5 <= len(text) <= 20 and all(char.isalnum() or char in "-_." for char in text)


def normalize_patient_id(patient_id: object) -> str:
    """Recorta y valida la cédula del paciente."""
    text = str(patient_id).strip()
    if not patient_id_is_valid(text):
        raise ConfigurationError(
            "La cédula del paciente debe tener entre 5 y 20 caracteres alfanuméricos",
            f"valor recibido: {text!r}",
        )
    return text


def build_csv_row(
    patient_id: object, label: str, probability: float, demo: bool
) -> tuple[str, str, str, str]:
    """Construye una fila saneada con cabecera de modo explícita."""
    return (
        sanitize_cell(patient_id),
        sanitize_cell(config.validate_label(label)),
        f"{float(probability):.2f}%",
        "demo-no-clinico" if demo else "modelo-real",
    )


def csv_destination(path: str | Path | None = None) -> Path:
    """Resuelve la ruta del CSV y crea su directorio padre."""
    destination = Path(path).expanduser() if path is not None else config.csv_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def save_result_csv(
    patient_id: object,
    label: str,
    probability: float,
    *,
    demo: bool,
    path: str | Path | None = None,
) -> Path:
    """Añade un registro al historial CSV, creando la cabecera si hace falta."""
    destination = csv_destination(path)
    row = build_csv_row(patient_id, label, probability, demo)
    needs_header = not destination.exists() or destination.stat().st_size == 0
    try:
        with destination.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter=",", lineterminator="\n")
            if needs_header:
                writer.writerow(CSV_HEADER)
            writer.writerow(row)
    except OSError as exc:
        raise ReportWriteError("No se pudo escribir el historial CSV", str(exc)) from exc
    return destination


def read_results_csv(path: str | Path | None = None) -> list[dict[str, str]]:
    """Lee el historial CSV como lista de diccionarios."""
    source = Path(path).expanduser() if path is not None else config.csv_path()
    if not source.exists():
        return []
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error) as exc:
        raise ReportWriteError("No se pudo leer el historial CSV", str(exc)) from exc


def build_pdf_report(
    *,
    patient: dict[str, str],
    label: str,
    probability: float,
    probabilities: dict[str, float],
    original: object,
    heatmap: object,
    demo: bool,
    low_confidence: bool,
    filename: str,
    analyzed_at: datetime,
    disclaimer: str,
    comment: dict | None = None,
    palette: dict[str, str] | None = None,
) -> bytes:
    """Construye el informe PDF (A4) y lo devuelve como bytes."""
    try:
        from PIL import Image
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (
            Image as RLImage,
        )
        from reportlab.platypus import (
            KeepTogether,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:
        raise DependencyMissingError("reportlab", "generación de PDF") from exc

    colors_map = {**config.PALETTE, **(palette or {})}
    primary = colors.HexColor(colors_map["primary_dark"])
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", parent=styles["Title"], fontSize=17, textColor=primary)
    h2 = ParagraphStyle("h2", parent=styles["Heading3"], textColor=primary)
    warn = ParagraphStyle(
        "warn", parent=body, backColor=colors.HexColor("#fff4e5"), borderColor=colors.HexColor("#e08a00"),
        borderWidth=1, borderPadding=8, leading=14,
    )

    def esc(value: object) -> str:
        text = str(value or "").strip() or "No registrado"
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def to_image(array: object, width_cm: float) -> RLImage:
        picture = array if isinstance(array, Image.Image) else Image.fromarray(normalize_to_uint8(array))
        picture = picture.convert("RGB")
        ratio = picture.height / picture.width
        reader = io.BytesIO()
        picture.save(reader, format="PNG")
        reader.seek(0)
        return RLImage(reader, width=width_cm * cm, height=width_cm * ratio * cm)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
        bottomMargin=1.8 * cm, title="Informe de apoyo diagnóstico por IA - Neumonía",
    )
    story: list = [Paragraph("Informe de apoyo diagnóstico por IA", h1)]
    story.append(Paragraph("Detección de neumonía en radiografía de tórax", ParagraphStyle(
        "sub", parent=body, alignment=1, textColor=colors.HexColor("#555555"))))
    story.append(Spacer(1, 0.4 * cm))
    if demo:
        story.append(Paragraph("<b>MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO.</b> "
                               "No se usó el modelo entrenado.", warn))
        story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Datos del paciente", h2))
    rows = [
        ["Nombre", esc(patient.get("nombre"))],
        ["Documento", esc(patient.get("documento"))],
        ["Edad", esc(patient.get("edad"))],
        ["Sexo", esc(patient.get("sexo"))],
        ["Observaciones", esc(patient.get("observaciones"))],
        ["Archivo analizado", esc(filename)],
        ["Fecha y hora", analyzed_at.strftime("%Y-%m-%d %H:%M")],
    ]
    table = Table([[Paragraph(f"<b>{k}</b>", body), Paragraph(v, body)] for k, v in rows],
                  colWidths=[4 * cm, 13 * cm])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                               ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef6f7")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [table, Spacer(1, 0.4 * cm)]

    story.append(Paragraph("Imágenes", h2))
    images = Table([[to_image(original, 7.4), to_image(heatmap, 7.4)],
                    [Paragraph("Radiografía cargada", small), Paragraph("Mapa de calor Grad-CAM", small)]],
                   colWidths=[8.5 * cm, 8.5 * cm])
    images.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    story += [images, Spacer(1, 0.3 * cm)]

    story.append(Paragraph("Resultado del modelo", h2))
    story.append(Paragraph(f"<b>Hallazgo sugerido por IA:</b> {esc(label)} "
                           f"(probabilidad {probability:.1f}%)", body))
    if low_confidence:
        story.append(Paragraph("<b>Confianza baja:</b> interprete este resultado con especial cautela.", body))
    prob_rows = [["Clase", "Probabilidad"]] + [[k, f"{v:.1f}%"] for k, v in probabilities.items()]
    prob_table = Table(prob_rows, colWidths=[9 * cm, 4 * cm])
    prob_table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                                    ("BACKGROUND", (0, 0), (-1, 0), primary),
                                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]))
    story += [Spacer(1, 0.2 * cm), prob_table, Spacer(1, 0.5 * cm)]
    if comment:
        block: list = [Paragraph("Comentario médico de apoyo", h2)]
        block.append(Paragraph(f"<b>{esc(comment['headline'])}</b>", body))
        block.append(Paragraph(esc(comment["interpretation"]), body))
        for alert in comment.get("alerts", []):
            block.append(Paragraph(f"<b>Atención:</b> {esc(alert)}", body))
        block.append(Paragraph("<b>Consideraciones para el médico tratante:</b>", body))
        block.extend(Paragraph(f"• {esc(item)}", body) for item in comment.get("recommendations", []))
        block.append(Spacer(1, 0.4 * cm))
        story.append(KeepTogether(block))
    story.append(Paragraph(f"<b>Aviso importante.</b> {esc(disclaimer)}", warn))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph("El mapa de calor Grad-CAM resalta las zonas que más influyeron en la "
                           "predicción del modelo; no delimita lesiones.", small))
    try:
        doc.build(story)
    except Exception as exc:
        raise ReportWriteError("No se pudo generar el informe PDF", str(exc)) from exc
    return buffer.getvalue()
