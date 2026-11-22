"""Generación de reportes CSV y PDF (JPS).

Los archivos generados contienen datos sensibles de pacientes: se escriben
siempre en un directorio explícito y las celdas se sane contra inyección de
fórmulas en hojas de cálculo.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from . import config
from .errors import ConfigurationError, DependencyMissingError, ReportWriteError
from .preprocessing import normalize_to_uint8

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


def generate_pdf_report(
    path: str | Path, *, title: str, lines: list[str], image: object | None = None
) -> Path:
    """Genera un PDF a partir de texto e imagen opcional (dependencias opcionales)."""
    try:
        import img2pdf
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise DependencyMissingError("Pillow/img2pdf", "generación de PDF") from exc
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    width, height = 900, (120 + 30 * len(lines) + (400 if image is not None else 0))
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 25), "UAO-Neumonia - " + title, fill="black")
    for index, line in enumerate(lines):
        draw.text((30, 65 + index * 30), line, fill="black")
    if image is not None:
        preview = Image.fromarray(normalize_to_uint8(image)).resize((320, 320))
        canvas.paste(preview, (30, 80 + 30 * len(lines)))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    try:
        with destination.open("wb") as handle:
            handle.write(img2pdf.convert(buffer.getvalue()))
    except Exception as exc:
        raise ReportWriteError("No se pudo escribir el reporte PDF", str(exc)) from exc
    return destination
