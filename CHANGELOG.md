# Changelog

All notable changes to KadalonAI are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Production-grade repository structure: `src/` package, `tests/`, `docs/`, `configs/`, `outputs/`, `scripts/`, `.github/`.
- Real-but-minimal implementations of CLAHE, White Balance, Dark Channel Prior, and Histogram Equalization in `src/enhancement/`.
- YOLOv8 trainer (`src/models/yolo_trainer.py`), inference engine (`src/models/inference.py`), and evaluator (`src/models/evaluation.py`).
- Data loaders, preprocessor, augmentation registry, and class-label unification in `src/data/`.
- Config loader, logger factory, and visualization helpers in `src/utils/`.
- Working CLI entry points: `scripts/train.py`, `scripts/evaluate.py`, `scripts/infer.py`, `scripts/unify_classes.py`, `scripts/setup_environment.sh`.
- 5 numbered starter notebooks (`01_*.ipynb`–`05_*.ipynb`) with explanatory markdown.
- CI workflow (`.github/workflows/ci.yml`) running ruff and pytest on Python 3.10 and 3.11.
- Bug report issue template.

### Changed
- Migrated `notebooks/unify_classes.py` to `scripts/unify_classes.py` (now a CLI wrapper) and added a proper `src/data/unify_classes.py` module.
- Moved 5 result PNGs from `outputs/` to `outputs/results/`.
- Renamed `notebooks/day9_histogram.ipynb.ipynb` to `notebooks/day9_histogram.ipynb` (fix double extension).
- Replaced corrupt 24-byte `.gitignore` with a comprehensive version.

## [1.0.0] - 2025-01-XX

### Added
- Initial dataset preparation: 14,731 combined underwater images from Naval, Mines, and Brackish sources.
- YOLOv8s pretrained weights (`notebooks/yolov8s.pt`).
- Exploratory notebooks: `day15_object_detection.ipynb`, `day9_histogram.ipynb`.
- Image results: comparison, complete analysis, and YOLO detection PNGs.
- Class unification script: `notebooks/unify_classes.py`.

[Unreleased]: https://github.com/Sashank2006/KadalonAI/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/Sashank2006/KadalonAI/releases/tag/v1.0.0
