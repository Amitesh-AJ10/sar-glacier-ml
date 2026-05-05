"""
app.py — FastAPI backend for the SAR Glacier Change Detection Web UI.

Endpoints:
  GET  /        — Serves index.html
  POST /detect  — Runs change detection, returns a Base64 PNG overlay
  GET  /results — Returns the pre-generated multi-model comparison PNG

Start with:  uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
"""

import os
import io
import sys
import base64
import numpy as np
import rasterio
from PIL import Image

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models import OtsuDetector, ResNetDetector, MobileNetDetector

# ---------------------------------------------------------------------------
# APP SETUP
# ---------------------------------------------------------------------------

app = FastAPI(title="SAR Glacier Change Detection API", version="1.0.0")

# Enable CORS so the frontend (file:// or different port) can call the API.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

STATIC_DIR  = os.path.join(os.path.dirname(__file__), "..", "static")
DATA_DIR    = "data"
BEFORE_TIF  = os.path.join(DATA_DIR, "before.tif")
AFTER_TIF   = os.path.join(DATA_DIR, "after.tif")
RESULTS_PNG = "results.png"

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ---------------------------------------------------------------------------
# REQUEST SCHEMA
# ---------------------------------------------------------------------------

class DetectRequest(BaseModel):
    """
    tile  : Area identifier — only "gangotri" is supported in v1.
    model : Which detector to run: "otsu" | "resnet" | "mobilenet"
    """
    tile:  str = "gangotri"
    model: str = "otsu"

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _load_band(path: str) -> np.ndarray:
    """Load a single-band GeoTIFF; raise HTTP 503 if data is missing."""
    if not os.path.exists(path):
        raise HTTPException(
            status_code=503,
            detail=f"'{path}' not found. Run `python src/data_loader.py` first."
        )
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def _to_base64_png(arr: np.ndarray, binary: bool) -> str:
    """
    Convert a 2-D result array to a Base64-encoded RGBA PNG suitable for
    Leaflet imageOverlay.

    binary=True  → red overlay where mask==1, transparent elsewhere (Otsu).
    binary=False → heat-map: alpha and red channel scale with change intensity.
    """
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    if binary:
        # Otsu mask: changed pixels → semi-transparent red.
        changed = arr > 0
        rgba[changed]  = [255, 50, 50, 180]
        rgba[~changed] = [0,   0,  0,  0]
    else:
        # Continuous map: intensity drives the red channel and alpha.
        intensity = (arr * 255).clip(0, 255).astype(np.uint8)
        rgba[:, :, 0] = intensity
        rgba[:, :, 1] = (intensity // 4)
        rgba[:, :, 3] = (intensity // 2 + 60).clip(0, 200)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the Leaflet web-map frontend from static/index.html."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found in static/")
    return HTMLResponse(open(index_path).read())


@app.post("/detect")
async def detect(req: DetectRequest):
    """
    Main inference endpoint.

    Flow:
      1. Load before/after GeoTIFFs from disk.
      2. Run the model the user selected.
      3. Return a Base64 RGBA PNG and change statistics as JSON.

    Response:
      { tile, model, changed_pct, bbox, image }
    """
    if req.tile != "gangotri":
        raise HTTPException(400, detail=f"Unknown tile '{req.tile}'. Only 'gangotri' is supported.")

    before = _load_band(BEFORE_TIF)
    after  = _load_band(AFTER_TIF)

    # Defensively align shapes in case of rounding during reprojection.
    if before.shape != after.shape:
        from skimage.transform import resize
        after = resize(after, before.shape, preserve_range=True).astype(np.float32)

    model_key = req.model.lower()
    if model_key == "otsu":
        result, is_binary = OtsuDetector().detect(before, after), True
    elif model_key == "resnet":
        result, is_binary = ResNetDetector().detect(before, after), False
    elif model_key == "mobilenet":
        result, is_binary = MobileNetDetector().detect(before, after), False
    else:
        raise HTTPException(400, detail=f"Unknown model '{req.model}'. Use otsu, resnet, or mobilenet.")

    changed_pct = float(
        100.0 * (result.sum() if is_binary else (result > 0.5).sum()) / result.size
    )

    return JSONResponse({
        "tile":        req.tile,
        "model":       model_key,
        "changed_pct": round(changed_pct, 2),
        "bbox":        [78.9, 30.8, 79.1, 31.0],
        "image":       _to_base64_png(result, is_binary),
    })


@app.get("/results")
async def get_results():
    """Return results.png (from evaluate.py) as a Base64 PNG, if it exists."""
    if not os.path.exists(RESULTS_PNG):
        return JSONResponse(
            status_code=404,
            content={"error": "results.png not found.", "hint": "Run `python src/evaluate.py` first."}
        )
    b64 = base64.b64encode(open(RESULTS_PNG, "rb").read()).decode()
    return JSONResponse({"image": f"data:image/png;base64,{b64}"})


@app.on_event("startup")
async def on_startup():
    """Log data-file status so the user knows immediately if they need to run data_loader."""
    print("\n" + "=" * 55)
    print("  SAR Glacier Change Detection — FastAPI Server")
    print("=" * 55)
    for label, path in [("Before", BEFORE_TIF), ("After", AFTER_TIF)]:
        if os.path.exists(path):
            print(f"  ✓ {label:6s}: {path}  ({os.path.getsize(path)/1e6:.1f} MB)")
        else:
            print(f"  ✗ {label:6s}: MISSING — run data_loader.py")
    print(f"\n  Open http://localhost:8000 in your browser.\n")
