# Dataset Card: Combined Underwater Imagery (KadalonAI v1)

> This dataset card follows the [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) and [Hugging Face dataset card](https://huggingface.co/docs/hub/datasets-cards) conventions. Domain-specific warnings (military framing, ethical considerations) are explicit.

## Summary

| | |
|---|---|
| **Name** | KadalonAI Combined Underwater Dataset (v1) |
| **Size** | 14,731 images |
| **Tasks** | Binary object detection (threat vs non-threat) |
| **Classes** | 0 = non-threat (28,518 instances), 1 = threat-like (125 instances) |
| **Sources** | Naval object detection (Roboflow), Underwater mines detection (Roboflow), Brackish underwater dataset |
| **Splits** | 80 / 10 / 10 train / val / test (seed 42) |
| **License** | Mixed (see Source breakdown) |
| **Image format** | JPG/PNG, RGB |
| **Annotation format** | YOLO TXT (class + normalized xywh) |
| **Class mapping** | Naval→1, Mines→1, Brackish→0 (see `src/data/unify_classes.py`) |

## Source breakdown

| Source | Original classes | Records | Class after unification | License (best-effort) |
|---|---|---|---|---|
| Naval object detection | various naval objects | ~6,200 | 1 (threat) | Public (Roboflow) |
| Underwater mines detection | mines | ~1,500 | 1 (threat) | Public (Roboflow) |
| Brackish underwater | fish, crabs, jellyfish | ~7,000 | 0 (non-threat) | Research use (Aalborg University) |

## Class imbalance

The dataset is **highly imbalanced**: 28,518 non-threat instances vs 125 threat instances (a ~228:1 ratio). This was an intentional choice driven by the data sources, not by class design. Any downstream model should report precision/recall separately per class and may benefit from:
- Class-weighted loss
- Focal loss
- Targeted data augmentation on the minority class
- Resampling strategies

## Recommended uses

- **In scope:** Binary object detection in coastal, moderately turbid underwater imagery at the COCO-pretrained YOLOv8s input scale (640×640).
- **Out of scope:** Open-ocean / abyssal imagery, real military threat detection (the source datasets are public proxies, not classified data), real-time deployment (this model was trained on CPU with only 10 epochs).

## Ethical considerations

1. **Dual-use risk.** This project is framed as "threat detection" using proxy public datasets. The model architecture is a general-purpose object detector, and the same code can detect any binary class pair. Maintainers do not condone using this work for harm.
2. **Label provenance.** The "threat" label was assigned by dataset origin (naval/mines source → threat) rather than by an independent human reviewer confirming each image actually shows a threat. Mislabeled "non-threat" Brackish images may contain visually similar objects (mines, debris).
3. **Privacy and consent.** All source images are from publicly available datasets. No personally identifiable information is in scope.
4. **Geographic bias.** All sources are coastal/estuarine. Generalization to open-ocean or arctic conditions is unknown.

## Data preparation

The class unification pipeline is reproducible. To regenerate the unified labels from raw source folders:

```bash
python scripts/unify_classes.py \
    --annotations datasets/processed/combined_dataset/labels/train \
    --sources <path-to-naval/train/images> <path-to-mines/train/images> <path-to-brackish/train/images> \
    --source-names naval mines brackish \
    --out outputs/results/unify_counts.json
```

## Known issues

- The 22MB `yolov8s.pt` pretrained checkpoint is checked into `notebooks/` and is **not** dataset content; it is referenced here only because it lives in the same directory tree.
- Some images in the Brackish source have low contrast or motion blur; no quality filtering was applied.
- Annotation drift between the three source datasets is possible (different annotation guidelines).

## Citation

```bibtex
@dataset{kadalonai_dataset_v1,
  title={KadalonAI Combined Underwater Dataset (v1)},
  author={Sashank},
  year={2025},
  url={https://github.com/Sashank2006/KadalonAI},
  note={Combination of three public underwater object detection datasets}
}
```
