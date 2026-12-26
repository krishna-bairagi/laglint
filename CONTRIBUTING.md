# Contributing to laglint

Thank you for contributing to `laglint`!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification Gates

Before opening a pull request, ensure every gate passes locally:

```bash
ruff check src tests examples
mypy --strict src
pytest -v -W error
python -O -m laglint.cli bench
python -O -m laglint.cli demo
python examples/01_quickstart_causality_audit.py
```

## Core Engineering Rules

- **Pure-Python + NumPy base wheel:** Keep `pandas`, `torch`, and `transformers` strictly optional under `src/laglint/adapters/`.
- **Exact mathematical oracles:** Never approximate rational invariants with naive floating-point loops when `fractions.Fraction` is exact.
- **No eager NumPy import on plugin load:** Keep `laglint.__init__` PEP 562 lazy so `import laglint.pytest_plugin` never imports `numpy`.
- **Every bug fix needs a regression test:** Add focused regression coverage under `tests/regression/`.
