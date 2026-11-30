"""Base de pacientes en CSV: búsqueda por nombre/documento y guardado."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

from . import config
from .errors import ReportWriteError
from .report import sanitize_cell

FIELDS = ("documento", "nombre", "edad", "sexo", "observaciones")


@dataclass(frozen=True)
class Patient:
    """Ficha mínima de un paciente."""

    documento: str
    nombre: str
    edad: str = ""
    sexo: str = ""
    observaciones: str = ""

    @property
    def label(self) -> str:
        """Texto para listas desplegables: ``Nombre — documento``."""
        return f"{self.nombre} — {self.documento}"

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def _resolve(path: str | Path | None) -> Path:
    return Path(path).expanduser() if path is not None else config.patients_path()


def load_patients(path: str | Path | None = None) -> list[Patient]:
    """Lee la base de pacientes ordenada por nombre; vacía si el archivo no existe."""
    source = _resolve(path)
    if not source.is_file():
        return []
    try:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error) as exc:
        raise ReportWriteError("No se pudo leer la base de pacientes", str(exc)) from exc
    patients = [
        Patient(**{field: (row.get(field) or "").strip() for field in FIELDS})
        for row in rows
        if (row.get("nombre") or "").strip()
    ]
    return sorted(patients, key=lambda item: item.nombre.casefold())


def search_patients(query: str, path: str | Path | None = None) -> list[Patient]:
    """Pacientes cuyo nombre o documento contienen el texto (sin distinguir mayúsculas)."""
    needle = query.strip().casefold()
    return [p for p in load_patients(path) if needle in p.nombre.casefold() or needle in p.documento]


def find_by_label(label: str, path: str | Path | None = None) -> Patient | None:
    """Devuelve el paciente que corresponde a una etiqueta ``Nombre — documento``."""
    return next((p for p in load_patients(path) if p.label == label), None)


def save_patient(patient: dict[str, str], path: str | Path | None = None) -> Patient:
    """Crea o actualiza (por documento) un paciente y reescribe el CSV."""
    nombre = str(patient.get("nombre", "")).strip()
    documento = str(patient.get("documento", "")).strip()
    if not nombre or not documento:
        raise ReportWriteError("Para guardar al paciente se requieren nombre y documento")
    record = Patient(
        documento=sanitize_cell(documento),
        nombre=sanitize_cell(nombre),
        edad=sanitize_cell(str(patient.get("edad", "")).strip()),
        sexo=sanitize_cell(str(patient.get("sexo", "")).strip()),
        observaciones=sanitize_cell(str(patient.get("observaciones", "")).strip()),
    )
    existing = [p for p in load_patients(path) if p.documento != record.documento]
    destination = _resolve(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for item in sorted([*existing, record], key=lambda x: x.nombre.casefold()):
                writer.writerow(item.as_dict())
    except OSError as exc:
        raise ReportWriteError("No se pudo guardar la base de pacientes", str(exc)) from exc
    return record
