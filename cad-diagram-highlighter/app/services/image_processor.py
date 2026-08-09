"""OpenCV preprocessing pipeline for diagram detection."""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def preprocess_for_detection(image: np.ndarray) -> dict[str, np.ndarray]:
    """
    Build derived images for detection from a copy of the input.

    The input image is never modified. Returns grayscale, blurred,
    binary, and edge maps suitable for OCR and structure detection.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR color image with shape (H, W, 3).")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11,
        2,
    )
    edges = cv2.Canny(blurred, 50, 150)

    logger.debug(
        "Preprocessed image shape=%s gray=%s binary=%s edges=%s",
        image.shape,
        gray.shape,
        binary.shape,
        edges.shape,
    )

    return {
        "gray": gray,
        "blurred": blurred,
        "binary": binary,
        "edges": edges,
    }
