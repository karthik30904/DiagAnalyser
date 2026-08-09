"""Tests for FastAPI endpoints."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@patch("app.routes.diagram.detect_text")
@patch("app.routes.diagram.detect_regions")
@patch("app.routes.diagram.detect_lines")
def test_analyze_diagram_success(
    mock_lines,
    mock_regions,
    mock_text,
    client,
    sample_png_bytes,
):
    from app.schemas.diagram import BoundingBox, DetectedLine, DetectedRegion, DetectedText

    mock_text.return_value = [
        DetectedText(text="TEST", confidence=90.0, bbox=BoundingBox(x=10, y=10, width=40, height=15))
    ]
    mock_regions.return_value = [
        DetectedRegion(label="section_1", area=5000, bbox=BoundingBox(x=20, y=20, width=80, height=80))
    ]
    mock_lines.return_value = [
        DetectedLine(x1=10, y1=180, x2=190, y2=180, length=180.0)
    ]

    response = client.post(
        "/api/v1/diagram/analyze",
        files={"image": ("diagram.png", sample_png_bytes, "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["original_image_url"].startswith("/uploads/")
    assert data["annotated_image_url"].startswith("/outputs/")
    assert len(data["detected_text"]) == 1
    assert len(data["detected_regions"]) == 1
    assert len(data["detected_lines"]) == 1
    assert data["image_width"] == 200
    assert data["image_height"] == 200


def test_analyze_diagram_rejects_invalid_file(client):
    response = client.post(
        "/api/v1/diagram/analyze",
        files={"image": ("bad.gif", b"fake", "image/gif")},
    )
    assert response.status_code == 400


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "docs" in response.json()
