PYTHON ?= $(shell command -v python3 >/dev/null 2>&1 && echo python3 || echo python)
PIP ?= $(PYTHON) -m pip
PYTEST ?= $(PYTHON) -m pytest
SRC := src/neumonia
TESTS := tests

.DEFAULT_GOAL := help
.PHONY: help install install-full test coverage run lint clean audit

help: ## Lista los objetivos disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Instala dependencias ligeras de ejecución y desarrollo
	@$(PIP) install -r requirements-dev.txt || $(PIP) install --user --break-system-packages -r requirements-dev.txt

install-full: ## Instala también TensorFlow, OpenCV, pydicom y el resto de dependencias GUI
	@$(PIP) install -r requirements.txt || $(PIP) install --user --break-system-packages -r requirements.txt

test: ## Ejecuta la suite de pruebas unitarias
	$(PYTEST) -q

coverage: ## Ejecuta pytest con reporte de cobertura
	$(PYTEST) --cov=$(SRC) --cov-report=term-missing -q

run: ## Smoke test headless en modo demo (sin modelo ni GUI)
	$(PYTHON) detector_neumonia.py --smoke

lint: ## Compila fuentes y detecta 'except: pass'
	$(PYTHON) -m compileall -q $(SRC) $(TESTS) detector_neumonia.py
	@$(PYTHON) -c "import pathlib,sys; bad=[str(p) for p in pathlib.Path('.').rglob('*.py') if 'except: pass' in p.read_text(encoding='utf-8')]; (sys.stderr.write('except: pass en '+', '.join(bad)+'\n'), sys.exit(1)) if bad else None"

clean: ## Elimina cachés y artefactos generados
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage coverage.xml build dist
	find . -maxdepth 1 -type f \( -name 'Reporte*.pdf' -o -name 'Reporte*.jpg' \) -delete

audit: ## Imprime el informe de auditoría JPS
	@$(PYTHON) -c "from pathlib import Path; print(Path('AUDIT.md').read_text(encoding='utf-8'))"
