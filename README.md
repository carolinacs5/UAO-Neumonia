# UAO-Neumonia — herramienta de apoyo (auditoría JPS)

Detección rápida de neumonía en radiografías de tórax (DICOM/JPEG/PNG) con
clasificación en tres clases —**bacteriana**, **normal**, **viral**— y mapa de
calor Grad-CAM. Proyecto original: https://github.com/dalquinones/UAO-Neumonia
(commit auditado `4149f28`). Informe completo en [`AUDIT.md`](AUDIT.md).

> **Aviso clínico:** sin el binario `WilhemNet86.h5` y los pesos entrenados,
> la herramienta solo funciona en **modo demostración**. Toda salida demo está
> marcada con `[MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO]`.
> No usar resultados demo para decisiones médicas.

## Requisitos

- Python 3.10+ (probado con 3.14.4).
- Para CLI, pruebas y preprocesamiento: `numpy`, `Pillow`, `pytest`.
- Para inferencia real y GUI: `tensorflow`, `opencv-python`, `pydicom`,
  `tkinter`, `img2pdf`, `tkcap`, `pyautogui` (`make install-full`) y el modelo
  `WilhemNet86.h5`, que **no está incluido** en el repositorio.

## Instalación

```bash
git clone https://github.com/dalquinones/UAO-Neumonia
cd UAO-Neumonia
make install          # dependencias ligeras: numpy, Pillow, pytest, pytest-cov
make install-full     # opcional: GUI + inferencia real
```

## Ejecución

```bash
make run                                   # smoke test headless en modo demo
python detector_neumonia.py --smoke        # equivalente
python detector_neumonia.py -i imagen.jpg --demo
python detector_neumonia.py -i imagen.dcm --demo --save-csv --output-dir ./salida
NEUMONIA_DEMO=true python detector_neumonia.py -i imagen.png --json
python detector_neumonia.py                # GUI si hay DISPLAY; si no, smoke test
```

Opciones principales: `--image/-i`, `--id`, `--demo`, `--smoke`, `--json`,
`--no-heatmap`, `--save-csv`, `--output-dir`.

## Pruebas y calidad

```bash
make test       # pytest -q (120 casos unitarios)
make coverage   # cobertura con reporte de líneas faltantes
make lint       # compilación y chequeo de 'except: pass'
make audit      # imprime AUDIT.md
make clean      # limpia cachés y reportes generados
```

Las pruebas son unitarias: no requieren red, GPU, modelo binario ni GUI.

## Configuración

Variables de entorno (prefijo `NEUMONIA_`):

| Variable | Propósito | Valor por defecto |
| --- | --- | --- |
| `NEUMONIA_DEMO` | Fuerza modo demostración | `false` |
| `NEUMONIA_MODEL_PATH` | Ruta del modelo `.h5` | `./WilhemNet86.h5` |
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
