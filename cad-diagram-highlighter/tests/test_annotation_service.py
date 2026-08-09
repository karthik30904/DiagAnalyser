"""Tests for annotation drawing."""

import numpy as np

from app.schemas.diagram import BoundingBox, DetectedLine, DetectedRegion, DetectedText
from app.services.annotation_service import annotate_image


def test_annotate_image_preserves_dimensions(sample_bgr_image: np.ndarray):
    texts = [
        DetectedText(
            text="TEST",
            confidence=90.0,
            bbox=BoundingBox(x=30, y=40, width=50, height=20),
        )
    ]
    regions = [
        DetectedRegion(
            label="section_1",
            area=10000,
            bbox=BoundingBox(x=20, y=20, width=100, height=100),
        )
    ]
    lines = [DetectedLine(x1=10, y1=180, x2=190, y2=180, length=180.0)]

    annotated = annotate_image(sample_bgr_image, texts, regions, lines)

    assert annotated.shape == sample_bgr_image.shape
    assert not np.array_equal(annotated, sample_bgr_image)


def test_annotate_image_does_not_modify_original(sample_bgr_image: np.ndarray):
    original_copy = sample_bgr_image.copy()
    texts = [
        DetectedText(
            text="Label",
            confidence=80.0,
            bbox=BoundingBox(x=10, y=10, width=30, height=15),
        )
    ]

    annotate_image(sample_bgr_image, texts, [], [])

    assert np.array_equal(sample_bgr_image, original_copy)


def test_annotate_image_draws_in_expected_region(sample_bgr_image: np.ndarray):
    texts = [
        DetectedText(
            text="MARK",
            confidence=95.0,
            bbox=BoundingBox(x=30, y=40, width=50, height=20),
        )
    ]
    annotated = annotate_image(sample_bgr_image, texts, [], [])

    # Pixel inside text bbox should differ after green rectangle is drawn
    assert not np.array_equal(annotated[40, 30], sample_bgr_image[40, 30])
