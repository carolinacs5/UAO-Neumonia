"""Interfaz de línea de comandos headless (JPS).

Permite ejecutar un smoke test sin modelo, sin GPU y sin servidor gráfico.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import config
from .errors import NeumoniaError
from .image_io import read_image
from .service import Prediction, analyze, format_prediction


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser de argumentos del CLI."""
    parser = argparse.ArgumentParser(
        prog="detector_neumonia.py",
        description="Detección de neumonía en radiografías (modo demo explícito).",
    )
    parser.add_argument("-i", "--image", type=Path, help="Ruta de la imagen DICOM/JPEG/PNG")
    parser.add_argument("--id", dest="patient_id", default="", help="Cédula del paciente")
    parser.add_argument("--demo", action="store_true", help="Fuerza el modelo de demostración")
    parser.add_argument("--smoke", action="store_true", help="Ejecuta una prueba headless")
    parser.add_argument("--json", action="store_true", help="Salida en JSON")
    parser.add_argument("--no-heatmap", action="store_true", help="Omite el mapa de calor")
    parser.add_argument("--save-csv", action="store_true", help="Guarda el resultado en CSV")
    parser.add_argument("--output-dir", type=Path, help="Directorio de salida de reportes")
    return parser


def smoke_test() -> Prediction:
    """Analiza una imagen sintética en modo demostración."""
    return analyze(np.zeros((8, 8, 3), dtype=np.uint8), demo=True)


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada del CLI; devuelve el código de salida."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.smoke:
            prediction = smoke_test()
        else:
            if args.image is None:
                print("Error: se requiere --image o --smoke", file=sys.stderr)
                return 2
            array, _ = read_image(args.image)
            demo = args.demo or config.is_demo_mode()
            prediction = analyze(array, demo=demo, generate_visual=not args.no_heatmap)
            if args.save_csv:
                from .reporting import save_result_csv

                csv_path = (
                    args.output_dir / "historial.csv" if args.output_dir is not None else None
                )
                save_result_csv(
                    args.patient_id,
                    prediction.label,
                    prediction.probability,
                    demo=prediction.demo,
                    path=csv_path,
                )
        if args.json:
            print(json.dumps(prediction.as_dict(), ensure_ascii=False))
        else:
            print(format_prediction(prediction))
        return 0
    except NeumoniaError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
