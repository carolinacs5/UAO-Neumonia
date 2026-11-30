"""Vista web (Streamlit) del detector de neumonía.

Es solo la *vista*: no conoce cómo se predice. Lee la imagen cargada, delega en
``neumonia.service.analyze`` y muestra clase, probabilidad y mapa de calor.

Ejecutar: ``make run``  (equivale a ``uv run streamlit run src/neumonia/web.py``).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import streamlit as st

from neumonia import config
from neumonia.errors import NeumoniaError
from neumonia.image_io import read_image, supported_extensions
from neumonia.model import load_model
from neumonia.service import analyze

_EXTENSIONS = [ext.lstrip(".") for ext in supported_extensions()]


@st.cache_resource(show_spinner="Cargando modelo…")
def get_model(force_demo: bool):
    """Carga el modelo una sola vez por sesión del servidor."""
    return load_model(force_demo=force_demo)


def run_analysis(uploaded, *, demo: bool):
    """Guarda la carga en un temporal, la lee y devuelve ``(imagen PIL, Prediction)``."""
    suffix = Path(uploaded.name).suffix.lower() or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
        handle.write(uploaded.getvalue())
        temp_path = Path(handle.name)
    try:
        array, display = read_image(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)
    model = get_model(demo)
    return display, analyze(array, model=model, demo=demo)


def main() -> None:
    st.set_page_config(page_title="Detector de neumonía", page_icon="🫁", layout="wide")
    st.title("🫁 Detector de neumonía en radiografías de tórax")
    st.caption("Clases: bacteriana · normal · viral — con mapa de calor Grad-CAM.")

    model_file = config.model_path()
    has_model = model_file.is_file()
    demo = config.is_demo_mode() or not has_model

    if demo:
        st.warning(
            f"**Modo demostración — NO válido para diagnóstico clínico.** "
            f"No se encontró el modelo en `{model_file}`. "
            "Copie allí el archivo `.h5` (se descarga del aula virtual; nunca se commitea)."
        )
    else:
        st.success(f"Modelo cargado desde `{model_file}`.")

    uploaded = st.file_uploader("Cargar radiografía", type=_EXTENSIONS)
    if uploaded is None:
        st.info("Suba una imagen .dcm, .jpg, .jpeg o .png para comenzar.")
        return

    try:
        display, result = run_analysis(uploaded, demo=demo)
    except NeumoniaError as exc:
        st.error(f"No se pudo procesar la imagen: {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - error inesperado: se informa, no se oculta
        st.error(f"Error inesperado: {exc}")
        return

    left, right = st.columns(2)
    left.image(display, caption="Radiografía cargada", use_container_width=True)
    right.image(result.heatmap, caption="Grad-CAM", use_container_width=True)

    st.subheader(f"Diagnóstico: {result.label}")
    st.metric("Probabilidad", f"{result.probability:.2f}%")
    st.caption(result.summary())


main()
