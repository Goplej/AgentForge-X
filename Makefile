PYTHON ?= python
VENV   ?= .venv

.PHONY: help install test lint fmt check demo doctor build clean

help:
	@echo "make install   install the package in editable mode with dev extras"
	@echo "make test      run the offline test suite"
	@echo "make lint      run ruff"
	@echo "make fmt       apply ruff fixes"
	@echo "make demo      run the CLI against the offline provider"
	@echo "make doctor    check provider connectivity"
	@echo "make build     build sdist and wheel"
	@echo "make clean     remove build artefacts and local traces"

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	ruff check .

fmt:
	ruff check . --fix

check: lint test

demo:
	agentforge-x run "What is (2 + 3) * 4 ** 2? Use the calculator tool." --provider fake

doctor:
	agentforge-x doctor

build:
	$(PYTHON) -m build

clean:
	rm -rf build dist *.egg-info .ruff_cache .pytest_cache traces
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
