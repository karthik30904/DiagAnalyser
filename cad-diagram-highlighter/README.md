# CAD Diagram Highlighter

A simple Python backend that analyzes CAD/engineering diagram images using OpenCV and Tesseract OCR. It returns the original image with detected sections, text, and structural elements highlighted and labeled.

## Features

- Upload PNG, JPG, or JPEG diagram images via REST API
- Detect text regions using Tesseract OCR with bounding boxes
- Detect major structural regions using contour analysis
- Detect important lines using Hough transform
- Draw annotations on top of the original image (never modifies the upload)
- Return structured JSON with all detections plus URLs to original and annotated images
- Interactive Swagger UI for testing

## Tech Stack

- Python, FastAPI, Uvicorn
- OpenCV, NumPy, Pillow
- Tesseract OCR (pytesseract)

## Prerequisites

### Tesseract OCR

**Windows:** Download and install from [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki). Ensure `tesseract` is on your PATH, or set:

```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

**Linux (Ubuntu/Debian):**

```bash
sudo apt-get install tesseract-ocr
```

Verify installation:

```bash
tesseract --version
```

## Setup

```bash
cd cad-diagram-highlighter
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload
```

Open Swagger UI: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## API

### `POST /api/v1/diagram/analyze`

Upload a diagram image as `multipart/form-data` with field name `image`.

**Example (curl):**

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/diagram/analyze" \
  -F "image=@path/to/diagram.png"
```

**Response:**

```json
{
  "success": true,
  "original_image_url": "/uploads/abc123.png",
  "annotated_image_url": "/outputs/abc123_annotated.png",
  "detected_text": [...],
  "detected_regions": [...],
  "detected_lines": [...],
  "image_width": 1920,
  "image_height": 1080
}
```

View images in browser:

- Original: `http://127.0.0.1:8000/uploads/abc123.png`
- Annotated: `http://127.0.0.1:8000/outputs/abc123_annotated.png`

## Detection Legend

| Type | Visual marker |
|------|---------------|
| Text | Green bounding box + label |
| Section/region | Blue rectangle with light fill |
| Line/structure | Red line overlay |

## Tests

```bash
pytest
```

## Limitations

This is a heuristic, OpenCV-based approach — not a machine-learning system. Detection quality depends on image clarity, contrast, and diagram complexity. Dense or low-contrast CAD drawings may produce noisy results.

## Project Structure

```
cad-diagram-highlighter/
├── app/
│   ├── main.py
│   ├── routes/diagram.py
│   ├── services/
│   │   ├── image_processor.py
│   │   ├── ocr_service.py
│   │   ├── structure_detector.py
│   │   └── annotation_service.py
│   ├── schemas/diagram.py
│   └── utils/image_utils.py
├── uploads/
├── outputs/
├── tests/
├── requirements.txt
└── README.md
```
