"""Draw detection overlays on the original diagram image."""

import logging

import cv2
import numpy as np

from app.schemas.diagram import DetectedLine, DetectedRegion, DetectedText
from app.utils.image_utils import COLOR_LABEL_BG, COLOR_LABEL_TEXT, COLOR_LINE, COLOR_REGION, COLOR_TEXT

logger = logging.getLogger(__name__)

LABEL_MAX_LENGTH = 30
REGION_ALPHA = 0.15
REGION_BORDER_THICKNESS = 3
TEXT_BORDER_THICKNESS = 2
LINE_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.45
FONT_THICKNESS = 1


def annotate_image(
    original: np.ndarray,
    texts: list[DetectedText],
    regions: list[DetectedRegion],
    lines: list[DetectedLine],
) -> np.ndarray:
    """
    Draw all detections on a copy of the original image.

    Drawing order: regions, lines, then text (text on top).
    Original dimensions and appearance are preserved underneath overlays.
    """
    annotated = original.copy()
    overlay = annotated.copy()

    for region in regions:
        _draw_region(overlay, region)

    cv2.addWeighted(overlay, REGION_ALPHA, annotated, 1 - REGION_ALPHA, 0, annotated)

    for region in regions:
        _draw_region_border(annotated, region)
        _draw_label(annotated, region.label, region.bbox.x, max(region.bbox.y - 6, 0))

    for idx, line in enumerate(lines, start=1):
        cv2.line(
            annotated,
            (line.x1, line.y1),
            (line.x2, line.y2),
            COLOR_LINE,
            LINE_THICKNESS,
        )
        mid_x = (line.x1 + line.x2) // 2
        mid_y = (line.y1 + line.y2) // 2
        _draw_label(annotated, f"line_{idx}", mid_x, mid_y, color=COLOR_LINE)

    for text_item in texts:
        bbox = text_item.bbox
        cv2.rectangle(
            annotated,
            (bbox.x, bbox.y),
            (bbox.x + bbox.width, bbox.y + bbox.height),
            COLOR_TEXT,
            TEXT_BORDER_THICKNESS,
        )
        label = _truncate(text_item.text)
        _draw_label(annotated, label, bbox.x, max(bbox.y - 6, 0), color=COLOR_TEXT)

    logger.info(
        "Annotated image with %d regions, %d lines, %d text blocks",
        len(regions),
        len(lines),
        len(texts),
    )
    return annotated


def _draw_region(overlay: np.ndarray, region: DetectedRegion) -> None:
    """Fill region bounding box on overlay layer."""
    bbox = region.bbox
    cv2.rectangle(
        overlay,
        (bbox.x, bbox.y),
        (bbox.x + bbox.width, bbox.y + bbox.height),
        COLOR_REGION,
        -1,
    )


def _draw_region_border(image: np.ndarray, region: DetectedRegion) -> None:
    """Draw thick region border."""
    bbox = region.bbox
    cv2.rectangle(
        image,
        (bbox.x, bbox.y),
        (bbox.x + bbox.width, bbox.y + bbox.height),
        COLOR_REGION,
        REGION_BORDER_THICKNESS,
    )


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int] = COLOR_REGION,
) -> None:
    """Draw a small label with background near a detection."""
    label = _truncate(text)
    if not label:
        return

    (text_w, text_h), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
    pad = 2
    top_left = (x, y - text_h - baseline - pad)
    bottom_right = (x + text_w + pad * 2, y + pad)

    cv2.rectangle(image, top_left, bottom_right, COLOR_LABEL_BG, -1)
    cv2.putText(
        image,
        label,
        (x + pad, y - pad),
        FONT,
        FONT_SCALE,
        color if color != COLOR_LINE else COLOR_LABEL_TEXT,
        FONT_THICKNESS,
        cv2.LINE_AA,
    )


def _truncate(text: str, max_len: int = LABEL_MAX_LENGTH) -> str:
    """Truncate long labels for readability."""
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
