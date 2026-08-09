"""CAD Diagram Highlighter — FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.routes.diagram import router as diagram_router
from app.utils.image_utils import OUTPUTS_DIR, UPLOADS_DIR, configure_tesseract, ensure_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize directories and optional Tesseract configuration on startup."""
    ensure_dirs()
    configure_tesseract()
    logger.info("CAD Diagram Highlighter started")
    yield


app = FastAPI(
    title="CAD Diagram Highlighter",
    description=(
        "Analyze CAD/engineering diagrams with OpenCV and Tesseract OCR. "
        "Returns the original image with detected text, regions, and lines highlighted."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(diagram_router, prefix="/api/v1")


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch unhandled exceptions and return a safe error response."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected error occurred."},
    )


app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/", tags=["Health"])
async def root() -> dict[str, str]:
    """Health check and API pointer."""
    return {
        "message": "CAD Diagram Highlighter API",
        "docs": "/docs",
        "analyze": "/api/v1/diagram/analyze",
    }
