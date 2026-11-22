#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Punto de entrada legado: solo orquesta CLI y GUI (JPS).

La lógica de dominio vive en ``src/neumonia``. Se conservan los nombres
públicos originales como delegados delgados para no romper integraciones.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from neumonia.cli import main as cli_main  # noqa: E402
from neumonia.gradcam import generate_heatmap  # noqa: E402
from neumonia.image_io import read_dicom_file as _read_dicom_file  # noqa: E402
from neumonia.image_io import read_jpg_file as _read_jpg_file  # noqa: E402
from neumonia.model import load_model  # noqa: E402
from neumonia.preprocessing import preprocess as _preprocess  # noqa: E402
from neumonia.service import analyze  # noqa: E402


def preprocess(array: object) -> object:
    """Delega en ``neumonia.preprocessing.preprocess``."""
    return _preprocess(array)


def read_dicom_file(path: str | Path) -> tuple[object, object]:
    """Delega en ``neumonia.image_io.read_dicom_file``."""
    return _read_dicom_file(path)


def read_jpg_file(path: str | Path) -> tuple[object, object]:
    """Delega en ``neumonia.image_io.read_jpg_file``."""
    return _read_jpg_file(path)


def predict(array: object) -> tuple[str, float, object]:
    """Devuelve ``(etiqueta, probabilidad, heatmap)`` como en la versión original."""
    result = analyze(array)
    return result.label, result.probability, result.heatmap


def grad_cam(array: object) -> object:
    """Delega en ``neumonia.gradcam.generate_heatmap``."""
    return generate_heatmap(array, load_model())


def main(argv: list[str] | None = None) -> int:
    """Ejecuta el CLI si hay argumentos; si no, intenta la GUI y luego el smoke test."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments:
        return cli_main(arguments)
    try:
        import tkinter  # noqa: F401

        from neumonia.gui import App

        if os.environ.get("DISPLAY") or os.name == "nt":
            App().run()
            return 0
        raise RuntimeError("No hay servidor gráfico disponible")
    except (ImportError, RuntimeError, OSError) as exc:
        print(f"GUI no disponible ({exc}); ejecutando smoke test en modo demo.", file=sys.stderr)
        return cli_main(["--smoke"])


if __name__ == "__main__":
    raise SystemExit(main())
