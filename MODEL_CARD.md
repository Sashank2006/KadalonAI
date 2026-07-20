# Model Card: KadalonAI YOLOv8s Underwater Threat Detector (v1.2)

> This model card follows the [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) convention. It is intended to give downstream users enough context to decide whether this model is appropriate for their use case.

## Model details

| | |
|---|---|
| **Model name** | KadalonAI-YOLOv8s-v1.2 |
| **Architecture** | YOLOv8s (Ultralytics) |
| **Input** | RGB image, 640×640, normalized |
| **Output** | Bounding boxes, class id, confidence |
| **Number of classes** | 2 (`non_threat=0`, `threat=1`) |
| **Pre-training** | COCO 2017 (80 classes) |
| **Fine-tuning** | Combined underwater dataset (14,731 images, 10 epochs, CPU) |
| **Released** | January 2025 |
| **License** | MIT |

## Intended use

- **Primary use:** research and educational demonstration of how classical image enhancement (CLAHE, White Balance, Dark Channel Prior, Histogram Equalization) interacts with a modern object detector on a domain-shifted dataset.
- **Out-of-scope use:** real military threat detection, safety-critical applications, deployment in environments materially different from the training distribution.

## Training data

See [`data/README.md`](data/README.md) for the full dataset card. Summary:
- 14,731 combined images from three public sources.
- Severe class imbalance: 28,518 non-threat vs 125 threat instances.
- 80/10/10 stratified split, random seed 42.

## Evaluation results

Reported on the held-out 10% test split after 10 training epochs on CPU:

| Metric | Value |
|---|---|
| mAP50 | 0.848 |
| mAP50-95 | (not reported) |
| Precision | 0.982 |
| Recall | 0.743 |
| F1 | 0.846 |

Per-class metrics are not separately reported because of the class imbalance (the mAP score reflects the dominant non-threat class).

## Quantitative analysis: enhancement impact

The headline finding of this project. Confidence change (raw → enhanced, lower is worse for the detector):

| Image | Raw conf | Enhanced (CLAHE) conf | Change |
|---|---|---|---|
| 1 | 0.000 | 0.000 | 0.000 |
| 2 | 0.653 | 0.312 | **−0.341** |
| 3 | 0.456 | 0.461 | +0.005 |
| **Mean** | — | — | **−0.112** |

The 3-image sample is too small to draw strong conclusions. The notebook [`notebooks/05_results_analysis.ipynb`](notebooks/05_results_analysis.ipynb) reproduces this analysis.

## Caveats and recommendations

1. **The training was short** (10 epochs, CPU). The model has likely not converged. Reported numbers should be considered a lower bound, not a true ceiling.
2. **Class imbalance is severe.** Per-class precision/recall, ROC, and PR curves are the right evaluation tools, not aggregate mAP.
3. **No domain adaptation.** Enhancement was applied as a preprocessing step, not as part of the model. Domain-adversarial training or test-time adaptation would likely improve robustness.
4. **No calibration analysis.** Reported confidences are not calibrated; do not treat them as probabilities without additional analysis.

## How to use

CLI:

```bash
python scripts/infer.py --image images/2.png --model outputs/models/best.pt --conf 0.25
```

Python:

```python
from src.models.inference import Detector
detector = Detector(model_path="outputs/models/best.pt", device="cpu", confidence_threshold=0.25)
detections = detector.predict_path("images/2.png")
```

HTTP API:

```bash
docker build -t kadalonai:latest .
docker run --rm -p 8000:8000 kadalonai:latest
curl -X POST -F "image=@images/2.png" http://localhost:8000/detect
```

## Ethical considerations

See [`data/README.md`](data/README.md#ethical-considerations). The "threat" framing is a research convenience; this model is not suitable for safety-critical or military use without substantial additional work.

## Citation

```bibtex
@software{kadalonai_v1_2,
  title={KadalonAI YOLOv8s Underwater Threat Detector (v1.2)},
  author={Sashank},
  year={2025},
  url={https://github.com/Sashank2006/KadalonAI},
  version={1.2.0}
}
```

## Contact

Open an issue on the [GitHub repo](https://github.com/Sashank2006/KadalonAI/issues) for questions, bug reports, or model card corrections.
