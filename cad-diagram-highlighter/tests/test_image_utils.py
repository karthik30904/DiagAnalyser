"""Tests for image validation and utility helpers."""

import numpy as np
import pytest
from fastapi import HTTPException

from app.schemas.diagram import BoundingBox
from app.utils.image_utils import decode_image_from_bytes, validate_upload


def test_validate_upload_accepts_png():
    ext = validate_upload("diagram.png", "image/png", 1024)
    assert ext == ".png"


def test_validate_upload_accepts_jpg():
    ext = validate_upload("photo.jpg", "image/jpeg", 1024)
    assert ext == ".jpg"


def test_validate_upload_rejects_unsupported_extension():
    with pytest.raises(HTTPException) as exc_info:
        validate_upload("file.gif", "image/gif", 1024)
    assert exc_info.value.status_code == 400
    assert "Unsupported file type" in exc_info.value.detail


def test_validate_upload_rejects_oversized_file():
    with pytest.raises(HTTPException) as exc_info:
        validate_upload("big.png", "image/png", 21 * 1024 * 1024)
    assert exc_info.value.status_code == 413


def test_decode_image_from_bytes_valid_png(sample_png_bytes: bytes):
    image = decode_image_from_bytes(sample_png_bytes)
    assert image.ndim == 3
    assert image.shape[2] == 3
    assert image.shape[0] == 200
    assert image.shape[1] == 200


def test_decode_image_from_bytes_invalid_data():
    with pytest.raises(HTTPException) as exc_info:
        decode_image_from_bytes(b"not-an-image")
    assert exc_info.value.status_code == 400


def test_bounding_box_coordinates():
    bbox = BoundingBox(x=10, y=20, width=100, height=50)
    assert bbox.x + bbox.width == 110
    assert bbox.y + bbox.height == 70


def test_decode_rejects_oversized_dimensions():
    """Synthetic header-only check: create minimal valid decode path via mock dimensions."""
    import cv2

    huge = np.zeros((8001, 100, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".png", huge)
    with pytest.raises(HTTPException) as exc_info:
        decode_image_from_bytes(encoded.tobytes())
    assert exc_info.value.status_code == 400
    assert "exceed maximum" in exc_info.value.detail
