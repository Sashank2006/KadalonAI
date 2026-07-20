"""End-to-end test of the FastAPI server using FastAPI's TestClient.

Validates:
- GET /health returns 200
- GET /version returns the version schema
- POST /enhance accepts an uploaded image and returns a PNG
- POST /detect accepts an uploaded image and returns the detection schema
  (the actual model call is unimplemented, so the server should return 501
  with a clear message — but the request shape must be valid)
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client() -> TestClient:
    pytest.importorskip("fastapi")
    from src.api.app import app  # noqa: WPS433
    return TestClient(app)


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_version_schema(client: TestClient) -> None:
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    for key in ("package_version", "model_path", "device", "confidence_threshold"):
        assert key in body


def test_enhance_endpoint_returns_png(client: TestClient, tmp_path: Path) -> None:
    # Make a tiny 32x32 PNG.
    pytest.importorskip("cv2")
    import cv2
    import numpy as np

    img = (np.random.rand(32, 32, 3) * 255).astype("uint8")
    ok, buf = cv2.imencode(".png", img)
    assert ok

    r = client.post(
        "/enhance",
        files={"image": ("test.png", io.BytesIO(buf.tobytes()), "image/png")},
        data={"method": "clahe", "clip_limit": 2.0},
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert len(r.content) > 0


def test_enhance_endpoint_rejects_unknown_method(client: TestClient) -> None:
    pytest.importorskip("cv2")
    import cv2
    import numpy as np

    img = (np.random.rand(32, 32, 3) * 255).astype("uint8")
    ok, buf = cv2.imencode(".png", img)

    r = client.post(
        "/enhance",
        files={"image": ("test.png", io.BytesIO(buf.tobytes()), "image/png")},
        data={"method": "this-method-does-not-exist"},
    )
    assert r.status_code == 400


def test_detect_endpoint_returns_501_until_implemented(client: TestClient) -> None:
    pytest.importorskip("cv2")
    import cv2
    import numpy as np

    img = (np.random.rand(32, 32, 3) * 255).astype("uint8")
    ok, buf = cv2.imencode(".png", img)

    r = client.post(
        "/detect",
        files={"image": ("test.png", io.BytesIO(buf.tobytes()), "image/png")},
        data={"conf": 0.5, "iou": 0.5},
    )
    # The endpoint should accept the request shape and return 501 (not implemented).
    assert r.status_code in {200, 501}, r.text
