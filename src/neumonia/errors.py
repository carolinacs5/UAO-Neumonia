"""Errores de dominio del proyecto UAO-Neumonia (JPS).

Todas las excepciones públicas derivan de :class:`NeumoniaError` para que
las capas superiores (CLI/GUI) puedan mostrar mensajes accionables.
"""

from __future__ import annotations


class NeumoniaError(Exception):
    """Error base de la aplicación.

    Args:
        message: Mensaje legible para la persona que usa la herramienta.
        detail: Información técnica adicional (ruta, dependencia, etc.).
    """

    def __init__(self, message: str, detail: str | None = None) -> None:
        self.message = message
        self.detail = detail
        super().__init__(message if detail is None else f"{message} ({detail})")


class ConfigurationError(NeumoniaError):
    """La configuración de entorno o de constantes no es válida."""


class DependencyMissingError(NeumoniaError):
    """Falta una dependencia opcional necesaria para una funcionalidad."""

    def __init__(self, dependency: str, feature: str | None = None) -> None:
        message = f"Falta la dependencia opcional '{dependency}'"
        if feature:
            message += f" requerida para {feature}"
        super().__init__(message, "Instálala con 'make install-full' si necesitas esa función")


class ImageReadError(NeumoniaError):
    """No fue posible leer el archivo de imagen."""


class InvalidImageError(NeumoniaError):
    """El arreglo de imagen no cumple las expectativas del pipeline."""


class UnsupportedFormatError(NeumoniaError):
    """La extensión del archivo no está soportada."""


class ModelUnavailableError(NeumoniaError):
    """El modelo entrenado no está disponible en este entorno."""

    def __init__(self, path: str | None = None) -> None:
        detail = f"Ruta esperada: {path}" if path else None
        super().__init__(
            "No se encontró el modelo entrenado; usa --demo para el modo de demostración",
            detail,
        )


class PredictionError(NeumoniaError):
    """La salida del modelo no tiene el formato esperado."""


class ReportWriteError(NeumoniaError):
    """No fue posible escribir el reporte CSV o PDF."""
