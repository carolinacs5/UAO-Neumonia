# UAO-Neumonia — herramienta de apoyo (auditoría JPS)

Detección rápida de neumonía en radiografías de tórax (DICOM/JPEG/PNG) con
clasificación en tres clases —**bacteriana**, **normal**, **viral**— y mapa de
calor Grad-CAM. Proyecto original: https://github.com/dalquinones/UAO-Neumonia
(commit auditado `4149f28`). Informe completo en [`AUDIT.md`](AUDIT.md).

> **Aviso clínico:** sin el binario `Model/conv_MLP_84.h5`,
> la herramienta solo funciona en **modo demostración**. Toda salida demo está
> marcada con `[MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO]`.
> No usar resultados demo para decisiones médicas.

## Requisitos

- [uv](https://docs.astral.sh/uv/) (gestiona Python 3.13 y las dependencias), Git y Make.
- El modelo entrenado `Model/conv_MLP_84.h5` (112 MB): se descarga del aula virtual
  o se solicita; **nunca se commitea** (`*.h5` está en `.gitignore`).
- Regla del curso: sin `pip` ni `requirements.txt`; todo en `pyproject.toml` + `uv.lock`.

## Instalación y ejecución

```bash
git clone https://github.com/carolinacs5/UAO-Neumonia
cd UAO-Neumonia
make install        # uv sync (crea .venv desde uv.lock)
mkdir Model         # y copie aquí conv_MLP_84.h5
make run            # Streamlit en http://localhost:8501
```

Sin el `.h5` la app abre en **modo demostración** (resultado no clínico, con aviso).
Verificación del modelo: `git ls-files | grep h5` debe devolver vacío.

## Interfaz web

Cargue una radiografía `.dcm`, `.jpg`, `.jpeg` o `.png`; la app muestra la imagen,
el Grad-CAM, la clase (bacteriana / normal / viral) y la probabilidad. La vista
(`src/neumonia/web.py`) solo delega en `neumonia.service.analyze` (patrón MVC).

## Pruebas y calidad

```bash
make test       # pytest
make check      # ruff + pytest
make coverage   # cobertura
make smoke      # CLI headless en modo demo
```

## Configuración

Variables de entorno (prefijo `NEUMONIA_`):

| Variable | Propósito | Valor por defecto |
| --- | --- | --- |
| `NEUMONIA_DEMO` | Fuerza modo demostración | `false` |
| `NEUMONIA_MODEL_PATH` | Ruta del modelo `.h5` | `./Model/conv_MLP_84.h5` |
| `NEUMONIA_IMAGE_SIZE` | Lado de la imagen de entrada | `512` |
| `NEUMONIA_CLAHE_CLIP_LIMIT` | Contraste CLAHE | `2.0` |
| `NEUMONIA_HEATMAP_TRANSPARENCY` | Peso del heatmap (0–1) | `0.8` |
| `NEUMONIA_CONV_LAYER` | Capa para Grad-CAM | `conv10_thisone` |
| `NEUMONIA_OUTPUT_DIR` | Directorio de CSV/PDF | `.` |

## Arquitectura

```
detector_neumonia.py   Punto de entrada legado (CLI/GUI + delegados)
src/neumonia/
  config.py            Constantes y variables de entorno
  errors.py            Excepciones de dominio
  image_io.py          Lectura DICOM/JPEG/PNG con imports diferidos
  preprocessing.py     Normalización, resize, gris y CLAHE (NumPy + OpenCV opcional)
  model.py             Carga del modelo y clasificación
  gradcam.py           Grad-CAM real y mapa demo
  service.py           Orquestación y resultado inmutable `Prediction`
  reporting.py         CSV saneado y PDF
  cli.py               CLI headless
  gui.py               Tkinter con import diferido
tests/                 Pruebas pytest por módulo
```

## Datos sensibles

`historial.csv` y los PDF se escriben solo en `NEUMONIA_OUTPUT_DIR` (por
defecto el directorio actual), contienen cédula, clase, probabilidad y modo,
y las celdas se sane contra inyección de fórmulas. No se envían datos a red.

## Limitaciones

- Sin modelo no hay inferencia clínica; el modo demo es determinista y no médico.
- La GUI requiere servidor gráfico y dependencias instaladas con `install-full`.
- Grad-CAM real necesita un modelo con grafo estático y la capa `conv10_thisone`.

## Créditos

Proyecto original de Isabella Torres Revelo y Nicolas Diaz Salazar.
La CNN está basada en Pasa, Golkov, Pfeifer, Cremers & Pfeifer,
*"Efficient Deep Network Architectures for Fast Chest X-Ray Tuberculosis
Screening and Visualization"*.
