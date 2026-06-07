# Makefile — flujo reproducible de la tarea MNIST (MLP vs CNN)
# Uso tipico:  make setup && make all
.PHONY: help setup test lint train report all clean reproduce

UV ?= uv
RUN = $(UV) run

help:
	@echo "Targets disponibles:"
	@echo "  setup    - Crea el entorno virtual e instala dependencias (uv sync)"
	@echo "  test     - Ejecuta la bateria de pruebas (pytest)"
	@echo "  lint     - Linter (ruff)"
	@echo "  train    - Entrena los 3 modelos + ablacion (scripts/run_all.py)"
	@echo "  report   - Compila el reporte LaTeX -> report/report.pdf"
	@echo "  all      - setup + lint + test + train + report"
	@echo "  reproduce- Alias de 'all' (reproduce todo de cero)"
	@echo "  clean    - Borra artefactos de compilacion LaTeX y caches (NO toca results/)"

setup:
	$(UV) sync --extra dev

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check .

train:
	$(RUN) python scripts/run_all.py

report:
	cd report && pdflatex -interaction=nonstopmode report.tex && \
	  bibtex report && \
	  pdflatex -interaction=nonstopmode report.tex && \
	  pdflatex -interaction=nonstopmode report.tex
	@echo "PDF generado en report/report.pdf"

all: setup lint test train report

reproduce: all

clean:
	rm -f report/*.aux report/*.log report/*.out report/*.toc report/*.bbl report/*.blg \
	      report/*.fls report/*.fdb_latexmk report/*.synctex.gz
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
