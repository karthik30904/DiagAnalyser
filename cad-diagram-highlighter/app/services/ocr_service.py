"""Tesseract OCR text detection service."""

import logging

import cv2
import numpy as np
import pytesseract
from pytesseract import Output, TesseractNotFoundError

from app.schemas.diagram import BoundingBox, DetectedText

logger = logging.getLogger(__name__)

OCR_CONFIG = "--psm 6"
LINE_GROUP_TOLERANCE = 12


def detect_text(gray: np.ndarray) -> list[DetectedText]:
    """
    Run OCR on a grayscale image and return detected text with bounding boxes.

    Coordinates are in the same space as the input gray image.
    """
    try:
        data = pytesseract.image_to_data(gray, output_type=Output.DICT, config=OCR_CONFIG)
    except TesseractNotFoundError as exc:
        logger.error("Tesseract OCR is not installed or not on PATH.")
        raise RuntimeError(
            "Tesseract OCR is not available. Install Tesseract and ensure it is on PATH."
        ) from exc

    words = _parse_word_detections(data)
    merged = _merge_words_into_lines(words)
    logger.info("OCR detected %d text blocks from %d words", len(merged), len(words))
    return merged


def _parse_word_detections(data: dict) -> list[DetectedText]:
    """Parse pytesseract image_to_data output into DetectedText word entries."""
    words: list[DetectedText] = []
    count = len(data["text"])

    for i in range(count):
        text = (data["text"][i] or "").strip()
        conf_raw = data["conf"][i]
        try:
            confidence = float(conf_raw)
        except (TypeError, ValueError):
            continue

        if confidence <= 0 or not text:
            continue

        words.append(
            DetectedText(
                text=text,
                confidence=confidence,
                bbox=BoundingBox(
                    x=int(data["left"][i]),
                    y=int(data["top"][i]),
                    width=int(data["width"][i]),
                    height=int(data["height"][i]),
                ),
            )
        )

    return words


def _merge_words_into_lines(words: list[DetectedText]) -> list[DetectedText]:
    """
    Merge horizontally aligned word boxes into line-level text blocks.

    Keeps CAD label output cleaner than raw per-word boxes.
    """
    if not words:
        return []

    sorted_words = sorted(words, key=lambda w: (w.bbox.y, w.bbox.x))
    lines: list[list[DetectedText]] = []
    current_line: list[DetectedText] = [sorted_words[0]]

    for word in sorted_words[1:]:
        ref_y = current_line[0].bbox.y
        if abs(word.bbox.y - ref_y) <= LINE_GROUP_TOLERANCE:
            current_line.append(word)
        else:
            lines.append(current_line)
            current_line = [word]

    lines.append(current_line)

    merged: list[DetectedText] = []
    for line_words in lines:
        merged.append(_merge_line(line_words))

    return merged


def _merge_line(words: list[DetectedText]) -> DetectedText:
    """Combine multiple word detections into one line-level bounding box."""
    xs = [w.bbox.x for w in words]
    ys = [w.bbox.y for w in words]
    rights = [w.bbox.x + w.bbox.width for w in words]
    bottoms = [w.bbox.y + w.bbox.height for w in words]

    x = min(xs)
    y = min(ys)
    width = max(rights) - x
    height = max(bottoms) - y
    text = " ".join(w.text for w in words)
    avg_conf = sum(w.confidence for w in words) / len(words)

    return DetectedText(
        text=text,
        confidence=round(avg_conf, 2),
        bbox=BoundingBox(x=x, y=y, width=width, height=height),
    )


def preprocess_for_ocr(gray: np.ndarray) -> np.ndarray:
    """
    Optional OCR-friendly preprocessing: slight upscale and denoise.

    Returns a new array; does not modify the input.
    """
    scaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.fastNlMeansDenoising(scaled, None, 10, 7, 21)
    return denoised
