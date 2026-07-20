# Security Policy

## Supported versions

| Version | Supported          |
| ------- | ------------------ |
| 1.x     | :white_check_mark: |
| < 1.0   | :x:                |

## Reporting a vulnerability

If you discover a security vulnerability in KadalonAI, please report it privately. **Do not** open a public GitHub issue for security problems.

- **Email:** sa.sashank@gmail.com (preferred for sensitive issues)
- **GitHub:** Open a [private security advisory](https://github.com/Sashank2006/KadalonAI/security/advisories/new) if email is not an option.

You should receive a response within 7 days. Please include:

1. A clear description of the issue and the impact (what an attacker can do).
2. Steps to reproduce or a proof-of-concept.
3. Affected versions.
4. Any suggested fix (optional).

## Scope

This project ships trained model weights, an inference API, and data-prep code. The relevant security concerns are:

- **Model weights (`*.pt`, `*.onnx`):** pickle-loadable and ONNX-importable, which is a known attack surface. Only load weights from trusted sources. The `outputs/models/` directory is gitignored; do not run untrusted checkpoints.
- **FastAPI server (`src/api/app.py`):** if deployed publicly, run behind a reverse proxy (nginx, Caddy) with rate limiting, set `API_WORKERS > 1` only when behind a process manager, and validate `MODEL_PATH` is a file you control.
- **Data pipeline (`src/data/unify_classes.py`, `scripts/unify_classes.py`):** writes to user-provided directories. Do not point `--annotations` at an unintended path.
- **Dependencies:** keep `requirements.txt` and `pyproject.toml` up to date. Dependabot is configured (`.github/dependabot.yml`).

## Out of scope

- Vulnerabilities in upstream libraries (ultralytics, torch, fastapi, opencv, etc.) — report them to the upstream maintainers.
- Theoretical issues without a working proof-of-concept.
- Issues that require the user to run untrusted code or weights.

## Disclosure policy

Once a fix is ready, we will:

1. Publish a new release with the patch.
2. Add a `SECURITY.md` entry describing the issue (post-fix).
3. Credit the reporter (unless they prefer to remain anonymous).
