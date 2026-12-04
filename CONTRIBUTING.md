# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Before opening a PR

```bash
ruff check src tests
ruff format src tests
pytest
```

## Guidelines

- **Physics first.** A new model ships with a test against theory or a known input
  (see [docs/VALIDATION.md](docs/VALIDATION.md)), not just a test that it runs.
- **Units in docstrings.** Every physical argument documents its unit (m, rad, rad/m, s, arcsec).
- **Reproducibility.** Functions that draw random numbers accept `rng: np.random.Generator | int | None`.
- **Vectorise.** Avoid Python loops over pixels. Loops over modes, frames or layers are fine.
- Keep modules under about 300 lines and public APIs typed.
