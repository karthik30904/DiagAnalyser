"""Shared pytest fixtures."""

import io

import cv2
import numpy as np
import pytest


@pytest.fixture
def sample_bgr_image() -> np.ndarray:
    """Create a simple 200x200 BGR test image with shapes and contrast."""
    image = np.ones((200, 200, 3), dtype=np.uint8) * 255
    cv2.rectangle(image, (20, 20), (120, 120), (0, 0, 0), 2)
    cv2.line(image, (10, 180), (190, 180), (0, 0, 0), 2)
    cv2.putText(image, "TEST", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    return image


@pytest.fixture
def sample_png_bytes(sample_bgr_image: np.ndarray) -> bytes:
    """Encode sample image as PNG bytes."""
    success, encoded = cv2.imencode(".png", sample_bgr_image)
    assert success
    return encoded.tobytes()


@pytest.fixture
def sample_upload_file(sample_png_bytes: bytes):
    """Minimal file-like upload object for API tests."""
    return ("diagram.png", io.BytesIO(sample_png_bytes), "image/png")
