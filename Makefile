# Atalhos para src/pipeline.py (sem make: python -m src.pipeline <alvo>)
PY ?= python

ifeq ($(OS),Windows_NT)
VENV_PY = .venv/Scripts/python
else
VENV_PY = .venv/bin/python
endif

.PHONY: tudo dados analise exemplo testes estilo limpar ambiente

# Pipeline completo
tudo:
	$(PY) -m src.pipeline tudo

# Coleta + painel
dados:
	$(PY) -m src.pipeline dados

# Modelos + relatórios
analise:
	$(PY) -m src.pipeline analise

# Pipeline com dados sintéticos
exemplo:
	$(PY) -m src.pipeline exemplo

testes:
	$(PY) -m pytest

estilo:
	ruff check src testes
	ruff format --check src testes

# Preserva dados/brutos/ e dados/interim/
limpar:
	$(PY) -m src.pipeline limpar

ambiente:
	$(PY) -m venv .venv
	$(VENV_PY) -m pip install -r requirements.txt
