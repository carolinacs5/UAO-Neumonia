"""Vista (Streamlit): ingreso de imagen, diagnóstico de apoyo e informe PDF.

Regla de dependencia: este módulo solo importa ``integrator``. No conoce
TensorFlow ni el modelo; solo muestra lo que el integrador le entrega.

Ejecutar: ``make run`` (equivale a ``uv run streamlit run src/ui.py``).
"""

from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src import integrator

_PALETTE = {
    "normal": ("#1b7f4c", "#e7f6ee"),
    "bacteriana": ("#b3261e", "#fdecea"),
    "viral": ("#b25e00", "#fff1e0"),
}
_SEXOS = ["No registrado", "Femenino", "Masculino", "Otro"]

_CSS = """
<style>
.block-container {padding-top: 1.2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#0b5563,#1b8a9a); color: #fff; padding: 1.1rem 1.5rem;
       border-radius: 14px; margin-bottom: .8rem;}
.hero h1 {margin: 0; font-size: 1.7rem; color: #fff;}
.hero p {margin: .2rem 0 0 0; opacity: .92;}
.ai-notice {background:#fff4e5; border-left: 6px solid #e08a00; padding: .8rem 1rem;
            border-radius: 8px; color:#5a3b00; margin-bottom: .8rem; font-size:.95rem;}
.card {border: 1px solid rgba(128,128,128,.3); border-radius: 14px; padding: 1rem 1.2rem;}
.result {border-radius: 14px; padding: 1.1rem 1.4rem; border: 2px solid; margin-bottom: .6rem;}
.result .tag {font-size:.8rem; letter-spacing:.08em; text-transform:uppercase; opacity:.8;}
.result .name {font-size:1.7rem; font-weight:700; line-height:1.2;}
.result .prob {font-size:1.05rem; margin-top:.2rem;}
.step {font-weight:700; color:#0b5563; font-size:1.05rem; margin:.2rem 0 .4rem 0;}
</style>
"""


def _safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")
    return cleaned or datetime.now().strftime("%Y%m%d_%H%M")


def _render_header() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>🫁 Apoyo diagnóstico por imágenes · Neumonía</h1>'
        "<p>Análisis de radiografías de tórax asistido por inteligencia artificial "
        "(bacteriana · viral · normal)</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="ai-notice">⚠️ <b>Aviso importante:</b> {integrator.AI_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


def _render_model_status(status: integrator.ModelStatus) -> None:
    if status.demo:
        st.warning(
            "**Modo demostración — NO válido para diagnóstico clínico.** No se encontró el "
            f"modelo entrenado en `{status.path}`. Copie allí el archivo `conv_MLP_84.h5`."
        )
    else:
        st.success("Modelo entrenado cargado y listo para analizar.", icon="✅")


def _patient_form() -> dict[str, str]:
    st.markdown('<div class="step">1 · Datos del paciente</div>', unsafe_allow_html=True)
    nombre = st.text_input("Nombre completo", key="p_nombre")
    col_a, col_b = st.columns(2)
    documento = col_a.text_input("Documento de identidad", key="p_doc")
    edad = col_b.number_input("Edad (años)", min_value=0, max_value=120, value=None, key="p_edad")
    sexo = st.selectbox("Sexo", _SEXOS, key="p_sexo")
    notas = st.text_area("Observaciones clínicas (opcional)", height=80, key="p_notas")
    return {
        "nombre": nombre,
        "documento": documento,
        "edad": "" if edad is None else str(int(edad)),
        "sexo": "" if sexo == "No registrado" else sexo,
        "observaciones": notas,
    }


def _upload_and_analyze():
    st.markdown('<div class="step">2 · Radiografía de tórax</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Cargar imagen (.dcm, .jpg, .jpeg, .png)", type=integrator.upload_extensions(), key="uploader"
    )
    if uploaded is None:
        st.session_state.pop("analysis", None)
        return None
    file_key = f"{uploaded.name}-{uploaded.size}"
    if st.button("🔍 Analizar radiografía", type="primary"):
        try:
            with st.spinner("Analizando la radiografía…"):
                result = integrator.analyze_upload(uploaded.name, uploaded.getvalue())
            st.session_state["analysis"] = (file_key, result)
        except integrator.NeumoniaError as exc:
            st.session_state.pop("analysis", None)
            st.error(f"No se pudo procesar la imagen: {exc}")
        except Exception as exc:  # noqa: BLE001 - error inesperado: se informa, no se oculta
            st.session_state.pop("analysis", None)
            st.error(f"Error inesperado: {exc}")
    stored = st.session_state.get("analysis")
    if stored and stored[0] == file_key:
        return stored[1]
    if stored:
        st.info("Se cargó una imagen nueva. Pulse **Analizar radiografía** para actualizar.")
    return None


def _render_result(result, patient: dict[str, str]) -> None:
    prediction = result.prediction
    color, background = _PALETTE.get(prediction.label, ("#333333", "#f2f2f2"))
    st.markdown('<div class="step">3 · Resultado del análisis</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result" style="border-color:{color};background:{background};color:{color}">'
        f'<div class="tag">Hallazgo sugerido por IA</div>'
        f'<div class="name">{integrator.display_label(prediction.label)}</div>'
        f'<div class="prob">Probabilidad: <b>{prediction.probability:.1f}%</b></div></div>',
        unsafe_allow_html=True,
    )
    if prediction.demo:
        st.error("Resultado de demostración: no corresponde a un análisis del modelo entrenado.")
    elif prediction.low_confidence:
        st.warning("**Confianza baja.** Interprete este resultado con especial cautela.")

    st.caption("Probabilidad por clase")
    for name, value in prediction.probabilities.items():
        st.progress(min(max(value / 100.0, 0.0), 1.0), text=f"{integrator.display_label(name)} — {value:.1f}%")

    left, right = st.columns(2)
    left.image(result.original, caption="Radiografía cargada", width="stretch")
    right.image(prediction.heatmap, caption="Mapa de calor Grad-CAM", width="stretch")
    with st.expander("¿Cómo interpretar el mapa de calor?"):
        st.write(
            "Las zonas en rojo/amarillo son las que más influyeron en la decisión del modelo. "
            "No delimitan lesiones ni sustituyen la lectura de la radiografía por un especialista."
        )

    st.warning(integrator.AI_DISCLAIMER, icon="⚠️")
    try:
        pdf = integrator.build_report_pdf(patient, result)
    except integrator.NeumoniaError as exc:
        st.error(f"No se pudo generar el informe PDF: {exc}")
        return
    st.download_button(
        "📄 Descargar informe PDF",
        data=pdf,
        file_name=f"informe_neumonia_{_safe_filename(patient['documento'])}.pdf",
        mime="application/pdf",
        type="primary",
    )


def main() -> None:
    st.set_page_config(page_title="Apoyo diagnóstico · Neumonía", page_icon="🫁", layout="wide")
    _render_header()
    _render_model_status(integrator.model_status())
    form_col, result_col = st.columns([1, 1.35], gap="large")
    with form_col:
        patient = _patient_form()
        result = _upload_and_analyze()
    with result_col:
        if result is None:
            st.markdown('<div class="step">3 · Resultado del análisis</div>', unsafe_allow_html=True)
            st.info("Complete los datos del paciente, cargue una radiografía y pulse **Analizar**. "
                    "Aquí verá el diagnóstico de apoyo, el mapa de calor y podrá descargar el informe en PDF.")
        else:
            _render_result(result, patient)


main()
