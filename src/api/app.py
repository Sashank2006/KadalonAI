"""FastAPI inference server for the YOLOv8 underwater threat detector.

Endpoints:
    GET  /health     - liveness probe
    GET  /version    - model + package version
    POST /detect     - run detection on an uploaded image (multipart form-data)
    POST /enhance    - apply one of the four enhancement methods (returns image bytes)
"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

# Lazy-import heavy deps inside handlers so the server can boot in environments
# without ultralytics / torch (e.g. CI smoke tests).
try:
    import cv2  # type: ignore
except ImportError as e:  # pragma: no cover
    cv2 = None
    _CV2_ERROR = e

logger = logging.getLogger("kadalonai.api")
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

app = FastAPI(
    title="KadalonAI Inference API",
    description="Underwater threat detection using image enhancement and YOLOv8.",
    version="1.0.0",
    contact={"name": "Sashank", "url": "https://github.com/Sashank2006/KadalonAI"},
    license_info={"name": "MIT"},
)


# ---------- Schemas ----------

class Detection(BaseModel):
    class_id: int = Field(..., description="Predicted class id (0 = non-threat, 1 = threat).")
    class_name: str = Field(..., description="Human-readable class name.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: List[float] = Field(
        ..., description="Bounding box as [x1, y1, x2, y2] in pixel coordinates."
    )


class DetectionResponse(BaseModel):
    image_width: int
    image_height: int
    num_detections: int
    detections: List[Detection]
    inference_ms: float


class VersionInfo(BaseModel):
    package_version: str
    model_path: str
    device: str
    confidence_threshold: float


# ---------- Health ----------

@app.get("/health", tags=["meta"])
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/version", response_model=VersionInfo, tags=["meta"])
def version() -> VersionInfo:
    return VersionInfo(
        package_version=os.environ.get("PACKAGE_VERSION", "1.0.0"),
        model_path=os.environ.get("MODEL_PATH", "outputs/models/best.pt"),
        device=os.environ.get("MODEL_DEVICE", "cpu"),
        confidence_threshold=float(os.environ.get("MODEL_CONFIDENCE_THRESHOLD", "0.5")),
    )


# ---------- Helpers ----------

def _read_upload_to_bgr(contents: bytes) -> np.ndarray:
    if cv2 is None:
        raise HTTPException(status_code=500, detail="opencv-python is not installed on the server")
    arr = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image")
    return img


def _run_detection(image: np.ndarray, conf: float) -> Dict[str, Any]:
    """Run the detector. Lazy-imports ultralytics to keep the boot path light."""
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise HTTPException(
            status_code=501,
            detail=f"Inference not yet wired up: {e}. This is a release-shape scaffold.",
        ) from e

    raise HTTPException(
        status_code=501,
        detail="Detector wiring is reserved for the next release. The endpoint "
               "validates request shape and decodes the image, but does not yet "
               "call the model. See src/models/inference.py for the integration point.",
    )


# ---------- Endpoints ----------

@app.post("/detect", response_model=DetectionResponse, tags=["inference"])
async def detect(
    image: UploadFile = File(..., description="Image to run detection on."),
    conf: float = Form(0.5, ge=0.0, le=1.0),
    iou: float = Form(0.5, ge=0.0, le=1.0),
) -> DetectionResponse:
    """Run YOLOv8 detection on an uploaded image.

    Args:
        image: Multipart form-data file. PNG / JPG / JPEG.
        conf: Confidence threshold (0-1).
        iou: IoU threshold for NMS (0-1).

    Returns:
        DetectionResponse with bounding boxes, classes, and confidences.
    """
    if image.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise HTTPException(status_code=415, detail=f"Unsupported content-type: {image.content_type}")

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty upload")

    bgr = _read_upload_to_bgr(contents)
    h, w = bgr.shape[:2]
    result = _run_detection(bgr, conf=conf)

    return DetectionResponse(
        image_width=w,
        image_height=h,
        num_detections=len(result.get("detections", [])),
        detections=result.get("detections", []),
        inference_ms=float(result.get("inference_ms", 0.0)),
    )


@app.post("/enhance", tags=["inference"])
async def enhance(
    image: UploadFile = File(...),
    method: str = Form("clahe", description="clahe | white_balance | dark_channel_prior | histogram_eq"),
    clip_limit: float = Form(2.0),
) -> Response:
    """Apply one of the four enhancement methods to an uploaded image and return the result as PNG.

    The image is decoded, enhanced, re-encoded, and returned. This is useful for
    previewing the enhancement effect before running detection.
    """
    if image.content_type not in {"image/png", "image/jpeg", "image/jpg"}:
        raise HTTPException(status_code=415, detail=f"Unsupported content-type: {image.content_type}")

    bgr = _read_upload_to_bgr(await image.read())

    if method == "clahe":
        from src.enhancement.clahe import apply_clahe
        out = apply_clahe(bgr, clip_limit=clip_limit, tile_grid_size=(8, 8))
    elif method == "white_balance":
        from src.enhancement.white_balance import apply_white_balance
        out = apply_white_balance(bgr)
    elif method == "dark_channel_prior":
        from src.enhancement.dark_channel_prior import apply_dark_channel_prior
        out = apply_dark_channel_prior(bgr)
    elif method == "histogram_eq":
        from src.enhancement.histogram_eq import apply_histogram_equalization
        out = apply_histogram_equalization(bgr)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown method '{method}'. Choose from clahe, white_balance, dark_channel_prior, histogram_eq.",
        )

    ok, buf = cv2.imencode(".png", out) if cv2 is not None else (False, None)
    if not ok or buf is None:
        raise HTTPException(status_code=500, detail="Failed to re-encode enhanced image")
    return Response(content=buf.tobytes(), media_type="image/png")


# ---------- Entrypoint ----------

def main() -> int:
    import uvicorn

    host = os.environ.get("API_HOST", "0.0.0.0")
    port = int(os.environ.get("API_PORT", "8000"))
    reload = os.environ.get("API_RELOAD", "false").lower() in {"1", "true", "yes"}
    workers = int(os.environ.get("API_WORKERS", "1"))

    uvicorn.run(
        "src.api.app:app",
        host=host,
        port=port,
        reload=reload,
        workers=workers,
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
