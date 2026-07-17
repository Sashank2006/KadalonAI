# API Reference

> **TODO**: generated API reference. Run `pydoc -w src/` (or use Sphinx / mkdocstrings)
> once the codebase stabilizes.

The main public entry points are:

- `src.enhancement.clahe.apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))`
- `src.enhancement.white_balance.apply_white_balance(image)`
- `src.enhancement.dark_channel_prior.apply_dark_channel_prior(image, window_size=15, omega=0.95)`
- `src.enhancement.histogram_eq.apply_histogram_equalization(image)`
- `src.models.yolo_trainer.YOLOTrainer(config_path, model_variant=None)`
- `src.models.inference.Detector(model_path, device='cpu', confidence_threshold=0.5)`
- `src.models.evaluation.YOLOEvaluator(config_path, model_path=None)`
- `src.data.unify_classes.merge_class_labels(annotation_dir, source_files, mapping=None)`
- `src.data.loader.load_image(path)` / `load_dataset(directory, extensions=...)`
- `src.utils.config.load_config(path)` / `src.utils.logger.get_logger(name)` / `src.utils.visualization.{plot_bounding_boxes, save_comparison}`
