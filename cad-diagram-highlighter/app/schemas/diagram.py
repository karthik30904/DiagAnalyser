"""Pydantic schemas for diagram analysis API."""

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Rectangle in original image coordinates."""

    x: int = Field(..., description="Left edge (pixels)")
    y: int = Field(..., description="Top edge (pixels)")
    width: int = Field(..., description="Box width (pixels)")
    height: int = Field(..., description="Box height (pixels)")


class DetectedText(BaseModel):
    """OCR-detected text with bounding box."""

    text: str = Field(..., description="Recognized text content")
    confidence: float = Field(..., description="OCR confidence score (0-100)")
    bbox: BoundingBox = Field(..., description="Text bounding box")


class DetectedRegion(BaseModel):
    """Large structural section detected via contours."""

    label: str = Field(..., description="Region label (e.g. section_1)")
    area: int = Field(..., description="Contour area in pixels")
    bbox: BoundingBox = Field(..., description="Region bounding box")


class DetectedLine(BaseModel):
    """Important line detected via Hough transform."""

    x1: int = Field(..., description="Start x coordinate")
    y1: int = Field(..., description="Start y coordinate")
    x2: int = Field(..., description="End x coordinate")
    y2: int = Field(..., description="End y coordinate")
    length: float = Field(..., description="Line length in pixels")


class DiagramAnalysisResponse(BaseModel):
    """Full analysis result returned by the API."""

    success: bool = Field(..., description="Whether analysis completed successfully")
    original_image_url: str = Field(..., description="URL path to the preserved original image")
    annotated_image_url: str = Field(..., description="URL path to the annotated image")
    detected_text: list[DetectedText] = Field(default_factory=list, description="OCR text detections")
    detected_regions: list[DetectedRegion] = Field(
        default_factory=list, description="Structural region detections"
    )
    detected_lines: list[DetectedLine] = Field(default_factory=list, description="Line detections")
    image_width: int = Field(..., description="Original image width in pixels")
    image_height: int = Field(..., description="Original image height in pixels")
