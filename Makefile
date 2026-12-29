.PHONY: test test-slow lint typecheck demo all

test:
	uv run pytest -q -m "not slow" --cov=capsule_memory --cov-fail-under=80

test-slow:
	uv run pytest -q -m slow

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy --strict src

demo:
	uv run python -m capsule_memory.cli.demo

all: lint typecheck test
