"""Vista (Streamlit): ingreso de imagen, diagnóstico de apoyo, comentario médico e informe PDF.

Regla de dependencia: este módulo solo importa ``integrator``. No conoce
TensorFlow ni el modelo; solo muestra lo que el integrador le entrega.

Ejecutar: ``make run`` (equivale a ``uv run streamlit run src/ui.py``).
"""

from __future__ import annotations

import html
import re
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src import integrator

_SEXOS = ["No registrado", "Femenino", "Masculino", "Otro"]
_NEW_PATIENT = "➕ Paciente nuevo (sin buscar)"

_CSS_TEMPLATE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Nunito+Sans:wght@400;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, label, input, textarea {font-family: '%font_body%', sans-serif;}
h1, h2, h3, .hero h1, .step, .result .name {font-family: '%font_heading%', sans-serif !important;}
.block-container {padding-top: 1.1rem; max-width: 1280px;}
.hero {background: linear-gradient(110deg, %primary%, %accent%); color: #fff; padding: 1.2rem 1.6rem;
       border-radius: 18px; margin-bottom: .9rem; box-shadow: 0 8px 22px rgba(108,43,217,.28);}
.hero h1 {margin: 0; font-size: 1.8rem; color: #fff;}
.hero p {margin: .25rem 0 0 0; opacity: .95;}
.ai-notice {background: %warning_bg%; border-left: 7px solid %warning%; padding: .85rem 1.1rem;
            border-radius: 10px; color: #5a3b00; margin-bottom: .9rem; font-size: .95rem;}
.step {font-weight: 700; color: %primary_dark%; font-size: 1.1rem; margin: .3rem 0 .5rem 0;}
.result {border-radius: 18px; padding: 1.2rem 1.5rem; border: 3px solid; margin-bottom: .8rem;}
.result .tag {font-size: .78rem; letter-spacing: .1em; text-transform: uppercase; opacity: .85; font-weight: 700;}
.result .name {font-size: 1.9rem; font-weight: 700; line-height: 1.15; margin-top: .15rem;}
.result .prob {font-size: 1.1rem; margin-top: .3rem;}
.bar-row {margin: .35rem 0;}
.bar-label {display: flex; justify-content: space-between; font-weight: 600; font-size: .92rem;}
.bar-track {background: #e9e4f7; border-radius: 999px; height: 13px; overflow: hidden;}
.bar-fill {height: 13px; border-radius: 999px;}
.comment {border-radius: 16px; padding: 1.1rem 1.4rem; background: #fff; border: 2px solid; margin: .6rem 0;}
.comment h4 {margin: 0 0 .4rem 0; font-family: '%font_heading%', sans-serif;}
.comment li {margin-bottom: .25rem;}
div.stButton > button[kind="primary"], div.stDownloadButton > button {
    border-radius: 12px; font-weight: 700; padding: .55rem 1.2rem;}
</style>
"""


def _css() -> str:
    css = _CSS_TEMPLATE
    for key, value in integrator.ui_theme().items():
        css = css.replace(f"%{key}%", value)
    return css


def _colors(label: str) -> tuple[str, str]:
    theme = integrator.ui_theme()
    return theme.get(label, theme["text"]), theme.get(f"{label}_bg", "#f2f2f2")


def _safe_filename(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_")
    return cleaned or datetime.now().strftime("%Y%m%d_%H%M")


def _render_header() -> None:
    st.markdown(_css(), unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>🫁 Apoyo diagnóstico por imágenes · Neumonía</h1>'
        "<p>Análisis de radiografías de tórax asistido por inteligencia artificial "
        "(bacteriana · viral · normal)</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="ai-notice">⚠️ <b>Aviso importante:</b> {html.escape(integrator.AI_DISCLAIMER)}</div>',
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


# ---------------------------------------------------------------- pacientes
def _fill_from_selection() -> None:
    """Callback: al elegir un paciente de la base se llenan los demás campos."""
    patient = integrator.find_patient(st.session_state.get("p_select", ""))
    state = st.session_state
    if patient is None:
        state["p_nombre"], state["p_doc"], state["p_edad"] = "", "", None
        state["p_sexo"], state["p_notas"] = _SEXOS[0], ""
        return
    state["p_nombre"] = patient.nombre
    state["p_doc"] = patient.documento
    state["p_edad"] = int(patient.edad) if patient.edad.isdigit() else None
    state["p_sexo"] = patient.sexo if patient.sexo in _SEXOS else _SEXOS[0]
    state["p_notas"] = patient.observaciones


def _save_current_patient() -> None:
    """Callback del botón: guarda o actualiza el paciente en la base."""
    state = st.session_state
    edad = state.get("p_edad")
    record = {
        "nombre": state.get("p_nombre", ""),
        "documento": state.get("p_doc", ""),
        "edad": "" if edad is None else str(int(edad)),
        "sexo": "" if state.get("p_sexo") == _SEXOS[0] else state.get("p_sexo", ""),
        "observaciones": state.get("p_notas", ""),
    }
    try:
        saved = integrator.save_patient(record)
    except integrator.NeumoniaError as exc:
        state["p_flash"] = ("error", str(exc))
        return
    state["p_select"] = saved.label
    state["p_flash"] = ("success", f"Paciente «{saved.nombre}» guardado en la base.")


def _patient_form() -> dict[str, str]:
    st.markdown('<div class="step">1 · Datos del paciente</div>', unsafe_allow_html=True)
    try:
        patients = integrator.list_patients()
    except integrator.NeumoniaError as exc:
        patients = []
        st.error(f"No se pudo leer la base de pacientes: {exc}")
    st.selectbox(
        "Buscar paciente (escriba el nombre o el documento)",
        [_NEW_PATIENT, *[p.label for p in patients]],
        key="p_select",
        on_change=_fill_from_selection,
        help="Al elegir un paciente de la base se llenan automáticamente los demás campos.",
    )
    nombre = st.text_input("Nombre completo", key="p_nombre")
    col_a, col_b = st.columns(2)
    documento = col_a.text_input("Documento de identidad", key="p_doc")
    edad = col_b.number_input("Edad (años)", min_value=0, max_value=120, value=None, key="p_edad")
    sexo = st.selectbox("Sexo", _SEXOS, key="p_sexo")
    notas = st.text_area("Antecedentes / observaciones clínicas", height=80, key="p_notas")
    st.button("💾 Guardar paciente en la base", on_click=_save_current_patient)
    flash = st.session_state.pop("p_flash", None)
    if flash:
        (st.success if flash[0] == "success" else st.error)(flash[1])
    return {
        "nombre": nombre,
        "documento": documento,
        "edad": "" if edad is None else str(int(edad)),
        "sexo": "" if sexo == _SEXOS[0] else sexo,
        "observaciones": notas,
    }


# ----------------------------------------------------------------- análisis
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


def _render_bars(probabilities: dict[str, float]) -> None:
    rows = []
    for name, value in probabilities.items():
        color, _ = _colors(name)
        width = min(max(value, 0.0), 100.0)
        rows.append(
            f'<div class="bar-row"><div class="bar-label"><span>{integrator.display_label(name)}</span>'
            f"<span>{value:.1f}%</span></div>"
            f'<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%;background:{color}"></div>'
            "</div></div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def _render_comment(result, patient: dict[str, str]) -> None:
    comment = integrator.clinical_comment(result, patient)
    color, background = _colors(result.prediction.label)
    items = "".join(f"<li>{html.escape(item)}</li>" for item in comment.recommendations)
    st.markdown(
        f'<div class="comment" style="border-color:{color};background:{background}">'
        f'<h4 style="color:{color}">🩺 Comentario médico de apoyo — {html.escape(comment.headline)}</h4>'
        f"<p>{html.escape(comment.interpretation)}</p>"
        f"<b>Consideraciones para el médico tratante:</b><ul>{items}</ul></div>",
        unsafe_allow_html=True,
    )
    for alert in comment.alerts:
        st.warning(alert, icon="⚠️")


def _render_result(result, patient: dict[str, str]) -> None:
    prediction = result.prediction
    color, background = _colors(prediction.label)
    st.markdown('<div class="step">3 · Resultado del análisis</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="result" style="border-color:{color};background:{background};color:{color}">'
        '<div class="tag">Hallazgo sugerido por IA</div>'
        f'<div class="name">{integrator.display_label(prediction.label)}</div>'
        f'<div class="prob">Probabilidad: <b>{prediction.probability:.1f}%</b></div></div>',
        unsafe_allow_html=True,
    )
    st.caption("Probabilidad por clase")
    _render_bars(prediction.probabilities)

    left, right = st.columns(2)
    left.image(result.original, caption="Radiografía cargada", width="stretch")
    right.image(prediction.heatmap, caption="Mapa de calor Grad-CAM", width="stretch")
    with st.expander("¿Cómo interpretar el mapa de calor?"):
        st.write(
            "Las zonas en rojo/amarillo son las que más influyeron en la decisión del modelo. "
            "No delimitan lesiones ni sustituyen la lectura de la radiografía por un especialista."
        )

    _render_comment(result, patient)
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
            st.info(
                "Busque o registre al paciente, cargue una radiografía y pulse **Analizar**. "
                "Aquí verá el diagnóstico de apoyo, el mapa de calor, el comentario médico y "
                "podrá descargar el informe en PDF."
            )
        else:
            _render_result(result, patient)


main()
