"""Image validation, I/O helpers, and shared constants."""

import logging
import os
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile, status

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_WIDTH = 8000
MAX_IMAGE_HEIGHT = 8000

# BGR colors for annotation drawing
COLOR_TEXT = (0, 200, 0)
COLOR_REGION = (255, 120, 0)
COLOR_LINE = (0, 0, 255)
COLOR_LABEL_BG = (255, 255, 255)
COLOR_LABEL_TEXT = (0, 0, 0)


def ensure_dirs() -> None:
    """Create upload and output directories if they do not exist."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logger.debug("Ensured directories: %s, %s", UPLOADS_DIR, OUTPUTS_DIR)


def get_extension(filename: str) -> str:
    """Return lowercase file extension including the dot."""
    return Path(filename).suffix.lower()


def validate_upload(filename: str | None, content_type: str | None, file_size: int) -> str:
    """
    Validate uploaded file metadata.

    Returns the normalized extension on success.
    Raises HTTPException on invalid input.
    """
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    ext = get_extension(filename)
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{content_type}'.",
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    return ext


def generate_unique_filename(original_name: str) -> str:
    """Generate a UUID-based filename preserving the original extension."""
    ext = get_extension(original_name)
    return f"{uuid.uuid4().hex}{ext}"


def decode_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Decode image bytes into a BGR numpy array.

    Raises HTTPException if decoding fails or dimensions exceed limits.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not decode image. Ensure the file is a valid PNG or JPEG.",
        )

    height, width = image.shape[:2]
    if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Image dimensions {width}x{height} exceed maximum "
                f"{MAX_IMAGE_WIDTH}x{MAX_IMAGE_HEIGHT}."
            ),
        )

    return image


async def read_upload_bytes(file: UploadFile) -> bytes:
    """Read all bytes from an UploadFile."""
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    return content


def save_image(image: np.ndarray, path: Path) -> None:
    """Save a BGR image to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save image to {path}.",
        )


def save_bytes(content: bytes, path: Path) -> None:
    """Save raw bytes to disk (preserves original upload exactly)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def configure_tesseract() -> None:
    """Set pytesseract command path from environment if provided."""
    tesseract_cmd = os.environ.get("TESSERACT_CMD")
    if tesseract_cmd:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        logger.info("Using Tesseract from TESSERACT_CMD: %s", tesseract_cmd)
