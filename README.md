# UAO-Neumonia — apoyo diagnóstico por IA (neumonía en radiografías de tórax)

Aplicación web local (Streamlit) que recibe una radiografía de tórax (`.dcm`, `.jpg`,
`.jpeg`, `.png`), clasifica en **bacteriana · normal · viral** con su probabilidad, muestra
el mapa de calor **Grad-CAM** y genera un **informe PDF**.

> ⚠️ **Aviso:** el resultado es generado por inteligencia artificial y es solo una herramienta
> de apoyo. No es un diagnóstico médico: la determinación diagnóstica y la conducta clínica
> deben ser realizadas por un profesional de la salud. Sin el modelo entrenado la app trabaja en
> **modo demostración**, claramente marcado como no válido para uso clínico.

Proyecto base: https://github.com/dalquinones/UAO-Neumonia (refactor del monolito, Módulo 1).

## Requisitos

- [uv](https://docs.astral.sh/uv/), Git y Make (Windows: `choco install make git -y`).
- Python 3.13 (fijado en `.python-version`; uv lo instala solo).
- Modelo entrenado `Model/conv_MLP_84.h5` (~112 MB): se descarga del aula virtual y **nunca
  se commitea** (`*.h5` está en `.gitignore`; `git ls-files | grep h5` debe salir vacío).
- Regla del curso: sin `pip` ni `requirements.txt`; todo en `pyproject.toml` + `uv.lock`.

## Comandos reproducibles

```bash
git clone https://github.com/carolinacs5/UAO-Neumonia
cd UAO-Neumonia
make install     # uv sync
mkdir Model      # copie aquí conv_MLP_84.h5
make run         # abre http://localhost:8501
make test        # pytest
make check       # ruff + pytest
```

Sin `make`: `uv sync`, `uv run streamlit run src/ui.py`, `uv run pytest -q`.

## Ejecutar en VS Code

1. `File → Open Folder…` y abra la carpeta `UAO-Neumonia`; instale las extensiones sugeridas
   (Python, Ruff).
2. Abra una terminal (`Ctrl+ñ`) y ejecute `uv sync`.
3. `Ctrl+Shift+P → Python: Select Interpreter` → `.venv\Scripts\python.exe`.
4. Ejecute con `Terminal → Run Task… → Ejecutar app (uv)`, con `make run`, o con depuración
   `F5` (configuración *Streamlit: src/ui.py*). Abra http://localhost:8501.
5. Pruebas: `Run Task → Pruebas (uv)` o el panel *Testing* de VS Code.

## Arquitectura (MVC) y diagrama de módulos

```mermaid
flowchart LR
    UI["ui.py<br/>Vista (Streamlit)"] --> INT["integrator.py<br/>Controlador / orquestador"]
    INT --> READ["read_img.py<br/>Leer DICOM y JPEG"]
    INT --> PRE["preprocess_img.py<br/>512×512, gris, CLAHE, normalizar"]
    INT --> LOAD["load_model.py<br/>Cargar el .h5 una sola vez"]
    INT --> CAM["grad_cam.py<br/>Mapa de calor"]
    INT --> REP["report.py<br/>Informe PDF"]
    INT --> CLI["clinical.py<br/>Comentario médico"]
    INT --> PAT["patients.py<br/>Base de pacientes"]
    LOAD -.-> CFG["config.py / errors.py"]
```

| Módulo | Responsabilidad única |
| --- | --- |
| `src/load_model.py` | Cargar el `.h5` una sola vez (o el modelo de demostración) |
| `src/read_img.py` | Leer DICOM y JPEG/PNG |
| `src/preprocess_img.py` | Resize 512×512, gris, CLAHE, normalizar |
| `src/grad_cam.py` | Generar y superponer el mapa de calor |
| `src/integrator.py` | Orquestar preprocesar → predecir → explicar → informar |
| `src/ui.py` | Mostrar: datos, carga de imagen, resultado, PDF |
| `src/report.py` | Construir el informe PDF (apoyo del integrador) |
| `src/clinical.py` | Comentario médico de apoyo según el hallazgo, la confianza y la edad |
| `src/patients.py` | Base de pacientes en CSV (`data/pacientes.csv`): buscar y guardar |
| `src/config.py`, `src/errors.py` | Constantes/variables de entorno y errores de dominio |

**Regla de dependencia:** `ui.py` solo importa `integrator`; nunca TensorFlow ni `load_model`
(verificado en `tests/test_architecture.py`).

## Configuración (variables de entorno)

| Variable | Propósito | Valor por defecto |
| --- | --- | --- |
| `NEUMONIA_MODEL_PATH` | Ruta del modelo `.h5` | `./Model/conv_MLP_84.h5` |
| `NEUMONIA_DEMO` | Fuerza modo demostración | `false` |
| `NEUMONIA_CONV_LAYER` | Capa para Grad-CAM | `conv10_thisone` |
| `NEUMONIA_HEATMAP_TRANSPARENCY` | Intensidad del mapa de calor (0–1) | `0.6` |

## Base de pacientes

`data/pacientes.csv` (columnas: documento, nombre, edad, sexo, observaciones) contiene **12 pacientes
ficticios** de ejemplo. En la interfaz, el buscador acepta nombre o documento y llena los demás
campos; el botón *Guardar paciente* crea o actualiza (por documento) un registro. Ruta configurable
con `NEUMONIA_PATIENTS_PATH`. **No suba datos reales de pacientes a Git.**

## Colores y tipografías

Se definen en un solo lugar: `PALETTE` y `FONTS` en `src/config.py` (interfaz e informe PDF), más
`.streamlit/config.toml` para el tema base de Streamlit.

## Privacidad

La app no envía datos a la red. El informe PDF se genera en memoria y se descarga desde el
navegador; solo se escribe en disco la base de pacientes cuando se pulsa *Guardar paciente*.

## Créditos

Proyecto original de Isabella Torres Revelo y Nicolas Diaz Salazar. La CNN se basa en Pasa,
Golkov, Pfeifer, Cremers & Pfeifer, *"Efficient Deep Network Architectures for Fast Chest X-Ray
Tuberculosis Screening and Visualization"*.
