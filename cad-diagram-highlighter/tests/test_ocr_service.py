"""Tests for OCR parsing and text detection."""

from unittest.mock import patch

import numpy as np

from app.services.ocr_service import _merge_line, _parse_word_detections, detect_text


MOCK_OCR_DATA = {
    "text": ["Hello", "World", "", "CAD"],
    "conf": ["92", "88", "-1", "75"],
    "left": [10, 60, 0, 10],
    "top": [20, 20, 0, 100],
    "width": [40, 45, 0, 30],
    "height": [15, 15, 0, 12],
}


def test_parse_word_detections_filters_empty_and_low_confidence():
    words = _parse_word_detections(MOCK_OCR_DATA)
    assert len(words) == 3
    assert words[0].text == "Hello"
    assert words[0].confidence == 92.0
    assert words[0].bbox.x == 10
    assert words[0].bbox.y == 20


def test_merge_line_combines_words():
    words = _parse_word_detections(MOCK_OCR_DATA)
    line_words = [w for w in words if w.bbox.y == 20]
    merged = _merge_line(line_words)
    assert merged.text == "Hello World"
    assert merged.bbox.x == 10
    assert merged.bbox.width == 95  # 60+45 - 10


@patch("app.services.ocr_service.pytesseract.image_to_data")
def test_detect_text_returns_merged_lines(mock_image_to_data):
    mock_image_to_data.return_value = MOCK_OCR_DATA
    gray = np.zeros((200, 200), dtype=np.uint8)

    results = detect_text(gray)

    assert len(results) == 2
    texts = {r.text for r in results}
    assert "Hello World" in texts
    assert "CAD" in texts


@patch("app.services.ocr_service.pytesseract.image_to_data")
def test_detect_text_empty_image(mock_image_to_data):
    mock_image_to_data.return_value = {
        "text": [""],
        "conf": ["-1"],
        "left": [0],
        "top": [0],
        "width": [0],
        "height": [0],
    }
    gray = np.zeros((100, 100), dtype=np.uint8)
    assert detect_text(gray) == []
