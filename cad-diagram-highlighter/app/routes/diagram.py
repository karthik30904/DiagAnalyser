"""Diagram analysis API routes."""

import asyncio
import logging
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.schemas.diagram import DiagramAnalysisResponse
from app.services.annotation_service import annotate_image
from app.services.image_processor import preprocess_for_detection
from app.services.ocr_service import detect_text
from app.services.structure_detector import detect_lines, detect_regions
from app.utils.image_utils import (
    OUTPUTS_DIR,
    UPLOADS_DIR,
    decode_image_from_bytes,
    generate_unique_filename,
    read_upload_bytes,
    save_bytes,
    save_image,
    validate_upload,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/diagram", tags=["Diagram Analysis"])


def _analyze_diagram(image: np.ndarray) -> tuple[list, list, list, np.ndarray]:
    """Run the full detection pipeline on an in-memory image copy."""
    processed = preprocess_for_detection(image)
    gray = processed["gray"]
    binary = processed["binary"]
    edges = processed["edges"]

    texts = detect_text(gray)
    regions = detect_regions(binary, image.shape)
    lines = detect_lines(edges, image.shape)
    annotated = annotate_image(image, texts, regions, lines)

    return texts, regions, lines, annotated


@router.post(
    "/analyze",
    response_model=DiagramAnalysisResponse,
    summary="Analyze a CAD diagram image",
    description=(
        "Upload a PNG or JPEG engineering diagram. The service detects text, "
        "structural regions, and major lines, then returns JSON metadata plus "
        "URLs to the original and annotated images."
    ),
)
async def analyze_diagram(
    image: UploadFile = File(..., description="CAD/engineering diagram image (PNG, JPG, JPEG)"),
) -> DiagramAnalysisResponse:
    """Accept an image upload and return analysis results with annotated output."""
    file_bytes = await read_upload_bytes(image)
    ext = validate_upload(image.filename, image.content_type, len(file_bytes))

    unique_name = generate_unique_filename(image.filename or f"upload{ext}")
    original_path = UPLOADS_DIR / unique_name
    annotated_name = f"{Path(unique_name).stem}_annotated{ext}"
    annotated_path = OUTPUTS_DIR / annotated_name

    save_bytes(file_bytes, original_path)

    diagram = decode_image_from_bytes(file_bytes)
    height, width = diagram.shape[:2]

    try:
        texts, regions, lines, annotated = await asyncio.to_thread(_analyze_diagram, diagram)
    except RuntimeError as exc:
        logger.error("Analysis failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error during diagram analysis")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Diagram analysis failed due to an internal error.",
        ) from exc

    save_image(annotated, annotated_path)

    return DiagramAnalysisResponse(
        success=True,
        original_image_url=f"/uploads/{unique_name}",
        annotated_image_url=f"/outputs/{annotated_name}",
        detected_text=texts,
        detected_regions=regions,
        detected_lines=lines,
        image_width=width,
        image_height=height,
    )
