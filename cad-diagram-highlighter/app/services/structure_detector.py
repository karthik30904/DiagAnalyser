"""Structural region and line detection using OpenCV."""

import logging
import math

import cv2
import numpy as np

from app.schemas.diagram import BoundingBox, DetectedLine, DetectedRegion

logger = logging.getLogger(__name__)

MIN_REGION_AREA_RATIO = 0.005  # 0.5% of image
MAX_REGION_AREA_RATIO = 0.40   # 40% of image
MAX_LINES = 50


def detect_regions(binary: np.ndarray, image_shape: tuple[int, ...]) -> list[DetectedRegion]:
    """
    Detect large rectangular/section regions using contours on a binary image.

    Args:
        binary: Inverted binary image from preprocessing.
        image_shape: Shape of the original image (height, width, ...).

    Returns:
        List of DetectedRegion sorted by area descending.
    """
    height, width = image_shape[:2]
    image_area = height * width
    min_area = image_area * MIN_REGION_AREA_RATIO
    max_area = image_area * MAX_REGION_AREA_RATIO

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[int, BoundingBox]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < 10 or h < 10:
            continue

        candidates.append((int(area), BoundingBox(x=x, y=y, width=w, height=h)))

    candidates.sort(key=lambda item: item[0], reverse=True)

    regions: list[DetectedRegion] = []
    for idx, (area, bbox) in enumerate(candidates, start=1):
        regions.append(
            DetectedRegion(
                label=f"section_{idx}",
                area=area,
                bbox=bbox,
            )
        )

    logger.info("Detected %d structural regions", len(regions))
    return regions


def detect_lines(edges: np.ndarray, image_shape: tuple[int, ...]) -> list[DetectedLine]:
    """
    Detect major lines using probabilistic Hough transform on edge map.

    Args:
        edges: Canny edge image from preprocessing.
        image_shape: Shape of the original image (height, width, ...).

    Returns:
        Up to MAX_LINES detected lines sorted by length descending.
    """
    height, width = image_shape[:2]
    min_line_length = max(int(width * 0.05), 30)

    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=80,
        minLineLength=min_line_length,
        maxLineGap=10,
    )

    if raw_lines is None:
        logger.info("No lines detected")
        return []

    detected: list[DetectedLine] = []
    for line in raw_lines:
        coords = np.asarray(line).flatten()
        x1, y1, x2, y2 = (int(v) for v in coords[:4])
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_line_length:
            continue
        detected.append(
            DetectedLine(x1=x1, y1=y1, x2=x2, y2=y2, length=round(length, 2))
        )

    detected = _deduplicate_lines(detected)
    detected.sort(key=lambda line: line.length, reverse=True)
    detected = detected[:MAX_LINES]

    logger.info("Detected %d lines", len(detected))
    return detected


def _deduplicate_lines(lines: list[DetectedLine], distance_threshold: float = 15.0) -> list[DetectedLine]:
    """Remove near-duplicate lines based on endpoint proximity."""
    unique: list[DetectedLine] = []

    for line in lines:
        is_duplicate = False
        for existing in unique:
            if _lines_similar(line, existing, distance_threshold):
                is_duplicate = True
                break
        if not is_duplicate:
            unique.append(line)

    return unique


def _lines_similar(a: DetectedLine, b: DetectedLine, threshold: float) -> bool:
    """Check if two lines have similar endpoints (order-independent)."""
    d1 = math.hypot(a.x1 - b.x1, a.y1 - b.y1) + math.hypot(a.x2 - b.x2, a.y2 - b.y2)
    d2 = math.hypot(a.x1 - b.x2, a.y1 - b.y2) + math.hypot(a.x2 - b.x1, a.y2 - b.y1)
    return min(d1, d2) < threshold * 2
