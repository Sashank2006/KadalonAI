# Contributing to KadalonAI

Thanks for your interest in contributing! This project investigates underwater object detection with image enhancement, and we welcome improvements to the code, documentation, datasets, and methodology.

## Quick start

```bash
git clone https://github.com/Sashank2006/KadalonAI.git
cd KadalonAI
make setup         # creates venv and installs dev deps
make test          # runs the test suite
make notebook-test # executes all starter notebooks end-to-end
```

## Development workflow

1. **Create a branch** from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. **Make your changes.** Keep commits small and well-described.
3. **Run the full check before pushing**:
   ```bash
   make format
   make lint
   make type-check
   make test
   ```
   Or simply: `pre-commit run --all-files`
4. **Open a pull request** against `main`. Fill in the PR template. Reference any related issue with `Fixes #N`.

## Coding conventions

- **Python 3.8+** baseline.
- **Style**: `black` + `isort` + `ruff` (configured in `pyproject.toml`).
- **Type hints**: encouraged for public functions; `mypy` is run in CI.
- **Docstrings**: Google-style. First line should be a one-sentence summary.
- **Tests**: every new module under `src/` should have a corresponding test file under `tests/`. Mark slow/GPU/integration tests with `@pytest.mark.{slow,gpu,integration}`.
- **Notebooks**: only add to `notebooks/01_*.ipynb` through `05_*.ipynb`; the existing `day*` notebooks are historical.

## Adding a new enhancement method

The four enhancement modules in `src/enhancement/` follow a consistent pattern:

```python
# src/enhancement/my_method.py
def apply_my_method(image: np.ndarray, **kwargs) -> np.ndarray:
    """One-line summary.

    Args:
        image: BGR uint8 image.
        **kwargs: Method-specific parameters.

    Returns:
        Enhanced BGR uint8 image.
    """
    ...
```

Then:

1. Add the import to `src/enhancement/__init__.py`.
2. Register the name in `configs/training_config.yaml` under `enhancement.default_method` (or a new entry).
3. Add a test in `tests/test_enhancement.py` that verifies shape and dtype preservation.

## Pull request checklist

- [ ] Code passes `make lint`, `make type-check`, `make test`
- [ ] New code has tests
- [ ] New public functions have docstrings
- [ ] If the change affects the project structure, this CONTRIBUTING.md and the README are still accurate
- [ ] No large model files are added to git (use DVC or Git LFS)
- [ ] No secrets, API keys, or `.env` files are committed

## Reporting bugs

Open an issue using the bug report template. Include:
- OS, Python version, key dependency versions
- The exact command you ran
- Full traceback if available
- Expected vs actual behavior

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
