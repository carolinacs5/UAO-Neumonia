# Auditoría JPS — UAO-Neumonia

| Campo | Valor |
| --- | --- |
| Repositorio | https://github.com/dalquinones/UAO-Neumonia |
| Commit auditado | `4149f28` |
| Fecha | 2026-11-21 |
| Estándar | Jan Project Standard (JPS) |
| Entorno | WSL/Linux, Python 3.14.4, pytest 9.2.0, pytest-cov 7.1.0, numpy 2.5.5, Pillow 13.0.0, GNU Make 4.4.1 (descargado localmente; no venía instalado). Sin TensorFlow, OpenCV, pydicom ni modelo `Model/conv_MLP_84.h5`. `DISPLAY=:0` presente; la verificación es headless. |

## 1. Resumen ejecutivo

El repositorio original no era importable: `detector_neumonia.py` referenciaba `tf`, `K` y `dicom` sin importarlos y dependía de un binario `Model/conv_MLP_84.h5` ausente. Toda la lógica (GUI, E/S, preprocesamiento, inferencia, Grad-CAM y reportes) estaba en un único archivo con imports globales de dependencias pesadas, sin Makefile ni pruebas. Se aplicó la refactorización JPS: 11 módulos con imports diferidos, configuración centralizada, errores de dominio, CLI headless con modo demostración **marcado explícitamente como no clínico**, Makefile con los ocho objetivos exigidos y una suite de **130 pruebas unitarias** (120 solicitadas + 10 adicionales). La verificación terminó con `130 passed`, smoke test correcto y cobertura total del 73.83 % (20.41 % en GUI por no ejecutar Tkinter). El único hallazgo no totalmente cerrado es JPS-002: el modelo entrenado sigue sin estar disponible, por lo que la inferencia real queda MITIGADA mediante el modo demo.
## 2. Alcance

- Archivos revisados: `README.md`, `requirements.txt`, `Dockerfile`, `.gitignore`, `detector_neumonia.py` (251 líneas originales).
- Comandos ejecutados: `git clone https://github.com/dalquinones/UAO-Neumonia`, `git fetch origin main`, `git checkout -B main --track origin/main`, `git log -1 --oneline`, importación directa del módulo original, `python3 -m pytest -q`, `make help`, `make install`, `make test`, `make coverage`, `make run`, `make lint`, `make clean`.
- Fuera de alcance: modelos binarios, datos clínicos/DICOM reales, Google Drive externo, ejecución de la interfaz Tkinter y de TensorFlow (no instalados).

## 3. Hallazgos

| ID | Severidad | Título | Evidencia | Impacto | Recomendación | Estado |
| --- | --- | --- | --- | --- | --- | --- |
| JPS-001 | P0 | Nombres no definidos en imports | `detector_neumonia.py:16-17,28-30,71` (`tf`, `K`, `dicom`) | `NameError` al importar o predecir | Imports diferidos y manejo de `ImportError` en `model.py`, `gradcam.py`, `image_io.py` | RESUELTO |
| JPS-002 | P0 | Modelo entrenado ausente | `README.md:76` nombra `Model/conv_MLP_84.h5`; no está en el repo | Sin inferencia real desde un clone limpio | Modo demo etiquetado + `ModelUnavailableError` accionable | MITIGADO |
| JPS-003 | P0 | Imports pesados y GUI en carga de módulo | `detector_neumonia.py:4-18` | Módulo no importable en headless/CI | GUI, PDF, DICOM y TF detrás de imports dentro de funciones | RESUELTO |
| JPS-004 | P1 | Arquitectura monopartida | Un archivo de 251 líneas; `README.md:55-81` describe módulos inexistentes | Baja mantenibilidad | 11 módulos en `src/neumonia/` con una responsabilidad cada uno | RESUELTO |
| JPS-005 | P2 | Sin automatización ni pruebas | Sin `Makefile`, `tests/` ni `requirements-dev.txt` | Sin verificación repetible | Makefile JPS + 130 pruebas pytest + `pyproject.toml` | RESUELTO |
| JPS-006 | P1 | Escritura CSV sin saneamiento | `detector_neumonia.py:214-219` | Inyección de fórmulas; ruta fija | `reporting.py`: `sanitize_cell`, cabecera, `NEUMONIA_OUTPUT_DIR` | RESUELTO |
| JPS-007 | P1 | API de Pillow obsoleta | `detector_neumonia.py:198,206` (`Image.ANTIALIAS`) | `AttributeError` con Pillow 13 | `gui.resample_filter()` usa `Image.Resampling.LANCZOS` con fallback | RESUELTO |
| JPS-008 | P2 | Divisiones por cero sin guardia | `detector_neumonia.py:37,75,86` | `NaN` en imágenes negras | `normalize_to_uint8` y `heatmap_from_arrays` con guardia de máximo cero | RESUELTO |
| JPS-009 | P2 | Parámetros hardcodeados | `detector_neumonia.py:59-64,92-98` | Sin configuración por entorno | `config.py` con 8 variables `NEUMONIA_*` | RESUELTO |
| JPS-010 | P1 | Extensiones ignoradas al cargar | `detector_neumonia.py:186-197` siempre llama a `read_dicom_file` | Fallo con JPG/PNG | `image_io.read_image` despacha por extensión | RESUELTO |
| JPS-011 | P3 | Documentación y Dockerfile deficientes | README sin pruebas/limitaciones; `python:latest` sin CMD | Reproducibilidad baja | README JPS + Dockerfile `python:3.12-slim` con `CMD --smoke` | RESUELTO |
| JPS-012 | P1 | Resultados reales y demo indistinguibles | Sin modo demo | Riesgo clínico | `Prediction.demo`, banner en CLI/JSON/CSV | RESUELTO |
| JPS-013 | P2 | Inferencia redundante | `detector_neumonia.py:56-57,23` (3 cargas/predicciones) | 3× coste | `service.analyze` carga y predice una sola vez | RESUELTO |
| JPS-014 | P3 | Borrado con índice inválido | `detector_neumonia.py:240-241` usa `PhotoImage` como índice | `TclError` al borrar | `gui.clear_text` usa `"1.0"` y lista de imágenes | RESUELTO |

### Severidades

- **P0 — Bloqueante:** el proyecto no importa, no ejecuta o pierde datos.
- **P1 — Alto:** arquitectura, seguridad o mantenibilidad comprometida.
- **P2 — Medio:** falta de pruebas, documentación o automatización.
- **P3 — Bajo:** estilo, nombres, pulimento.

## 4. Matriz de cumplimiento

| Requisito JPS | Antes | Después |
| --- | --- | --- |
| Arquitectura modular | NO | SÍ (11 módulos + entry point delgado) |
| Dependencias opcionales | NO | SÍ (imports diferidos; `make install` ligero vs `install-full`) |
| Makefile | NO | SÍ (`help`, `install`, `install-full`, `test`, `coverage`, `run`, `lint`, `clean`, `audit`) |
| Pruebas pytest | NO | SÍ (130 casos, 11 archivos de prueba + fixtures) |
| Cobertura | NO | SÍ (73.83 % total; 100 % en `errors.py` y `service.py`) |
| Documentación ejecutable | NO | SÍ (README con instalación, ejecución, pruebas y límites) |
| Distinción demo/real | NO | SÍ (banner en texto, JSON y CSV) |

## 5. Plan de remediación aplicado

1. Extracción de responsabilidades e imports diferidos → JPS-001, JPS-003, JPS-004, JPS-007, JPS-010, JPS-014.
2. `config.py` con variables `NEUMONIA_*`, `errors.py` con excepciones accionables y normalización con guardias → JPS-006, JPS-008, JPS-009.
3. `model.py`, `gradcam.py`, `service.py` y `cli.py`: una sola inferencia, modo demo explícito → JPS-002, JPS-012, JPS-013.
4. `Makefile`, `pyproject.toml`, `requirements-core.txt`, `requirements-dev.txt` y 130 pruebas unitarias → JPS-005.
5. README reescrito y Dockerfile reproducible → JPS-011.

## 6. Verificación

```text
$ make help
  help / install / install-full / test / coverage / run / lint / clean / audit

$ make test
........................................................................ [ 55%]
..........................................................               [100%]
130 passed in 1.67s

$ make run
[MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO] Clase: bacteriana | Probabilidad: 50.00%

$ make coverage
TOTAL                             721    182    154     21  73.83%
130 passed in 5.57s

$ make lint
python3 -m compileall -q src/neumonia tests detector_neumonia.py

$ make install
Requirement already satisfied: numpy>=1.24 ... pytest 9.2.0 ... pytest-cov 7.1.0

$ python3 detector_neumonia.py --smoke --json
{"label": "bacteriana", "probability": 50.0, "demo": true,
 "heatmap_shape": [8, 8, 3], "notice": "[MODO DEMOSTRACIÓN - NO VÁLIDO PARA DIAGNÓSTICO CLÍNICO]"}
```

El smoke test no necesita `--image`, modelo, GPU ni servidor gráfico. `__init__.py`, `errors.py` y `service.py` alcanzan 100 % de cobertura.

## 7. Limitaciones y recomendaciones futuras

- **JPS-002 queda MITIGADO:** el binario `Model/conv_MLP_84.h5` no está publicado; no se puede validar precisión clínica. La ruta real está implementada pero requiere modelo + `make install-full`.
- TensorFlow, OpenCV, pydicom, tkcap, img2pdf y pyautogui no están instalados en el entorno de auditoría; esas rutas se prueban con dobles (`FakeModel`, `fake_cv2`, `img2pdf` falso).
- La GUI no se ejecutó: sus ayudantes puros sí están cubiertos (8 pruebas), pero los widgets Tkinter requieren servidor gráfico y dependencias completas.
- `make` no venía instalado; se descargó GNU Make 4.4.1 en `/tmp/opencode/make-tool` para ejecutar la verificación sin permisos de root. En un entorno normal basta con tener `make` en el `PATH`.
- Se recomienda publicar el modelo y un dataset de prueba versionado, y añadir GitHub Actions con `make install && make test && make lint`.
