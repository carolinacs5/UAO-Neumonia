# Interfaz única del proyecto (regla del curso: solo uv; sin pip ni requirements.txt).
.DEFAULT_GOAL := help
.PHONY: help install run test coverage check clean

help: ## Lista los objetivos disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

install: ## Crea el entorno desde uv.lock (uv sync)
	uv sync

run: ## Abre la interfaz web en http://localhost:8501
	uv run streamlit run src/ui.py

test: ## Ejecuta las pruebas unitarias
	uv run pytest -q

coverage: ## Pruebas con cobertura
	uv run pytest --cov=src --cov-report=term-missing -q

check: ## Lint (ruff) + pruebas
	uv run ruff check .
	uv run pytest -q

clean: ## Elimina cachés y artefactos generados
	find . -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +
	rm -rf htmlcov .coverage coverage.xml build dist
