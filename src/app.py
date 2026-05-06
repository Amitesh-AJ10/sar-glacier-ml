"""
app.py — FastAPI backend for the SAR Glacier Change Detection Web UI.

Endpoints
---------
  GET  /           — Serves static/index.html
  POST /detect     — Legacy: runs change detection on pre-loaded GeoTIFFs,
                     returns a Base64 PNG overlay (tile-based, fixed BBox).
  POST /predict    — NEW: accepts a user-drawn bounding box, fetches
                     Sentinel-1 RTC data on-the-fly from the Microsoft
                     Planetary Computer, runs the U-Net (or Otsu), and
                     returns a Base64 melt-change overlay.
  GET  /results    — Returns the pre-generated multi-model comparison PNG.
  GET  /health     — Simple liveness check.

Start with:
  uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
"""

import os
import io
import sys
import base64
import warnings
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models import OtsuDetector, ResNetDetector, MobileNetDetector

# Try importing the U-Net detector; it's optional if checkpoint doesn't exist yet
try:
    from src.models import UNetDetector
    _UNET_AVAILABLE = True
except Exception:
    _UNET_AVAILABLE = False

# ---------------------------------------------------------------------------
# APP SETUP
# ---------------------------------------------------------------------------

app = FastAPI(title="SAR Glacier Change Detection API", version="2.0.0")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

BASE_DIR    = Path(__file__).resolve().parent.parent
STATIC_DIR  = BASE_DIR / "static"
DATA_DIR    = BASE_DIR / "data"
BEFORE_TIF  = DATA_DIR / "before.tif"
AFTER_TIF   = DATA_DIR / "after.tif"
RESULTS_PNG = BASE_DIR / "results.png"
CHECKPOINT  = BASE_DIR / "checkpoints" / "unet_best.pth"

# Gangotri glacier full bounding box (used as the clipping envelope)
GANGOTRI_BBOX = [78.9, 30.8, 79.1, 31.0]

# Maximum user-drawn BBox size in degrees (≈20×20 km at this latitude)
MAX_BBOX_DEG = 0.2

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# REQUEST / RESPONSE SCHEMAS
# ---------------------------------------------------------------------------

class DetectRequest(BaseModel):
    """Legacy endpoint schema."""
    tile:  str = "gangotri"
    model: str = "otsu"


class PredictRequest(BaseModel):
    """
    New dynamic inference request.

    bbox  : [min_lon, min_lat, max_lon, max_lat] — user-drawn rectangle.
    model : 'unet' | 'otsu'
    """
    bbox:  list[float]
    model: str = "unet"


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _load_band(path: Path) -> np.ndarray:
    """Load a single-band GeoTIFF; raise HTTP 503 if data is missing."""
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"'{path}' not found. Run `python src/data_loader.py` first.",
        )
    with rasterio.open(str(path)) as src:
        return src.read(1).astype(np.float32)


def _to_base64_png(arr: np.ndarray, binary: bool) -> str:
    """
    Convert a 2-D result array to a Base64-encoded RGBA PNG for Leaflet imageOverlay.

    binary=True  → red overlay where mask==1, transparent elsewhere (Otsu).
    binary=False → heat-map: alpha and colour channels scale with melt intensity.
    """
    h, w = arr.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    if binary:
        changed = arr > 0
        rgba[changed]  = [255, 50, 50, 180]
        rgba[~changed] = [0, 0, 0, 0]
    else:
        # Cyan-to-red gradient for melt intensity
        intensity = (arr * 255).clip(0, 255).astype(np.uint8)
        rgba[:, :, 0] = intensity                          # red channel
        rgba[:, :, 1] = (255 - intensity) // 3            # slight green for low vals
        rgba[:, :, 2] = (255 - intensity) // 2            # blue fades out with melt
        rgba[:, :, 3] = (intensity // 2 + 60).clip(0, 200)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _validate_bbox(bbox: list[float]) -> None:
    """Validate the user-supplied bounding box for size and containment."""
    if len(bbox) != 4:
        raise HTTPException(400, detail="bbox must have exactly 4 values: [min_lon, min_lat, max_lon, max_lat]")

    min_lon, min_lat, max_lon, max_lat = bbox

    if max_lon <= min_lon or max_lat <= min_lat:
        raise HTTPException(400, detail="Invalid bbox: max values must be greater than min values.")

    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat

    if lon_span > MAX_BBOX_DEG or lat_span > MAX_BBOX_DEG:
        raise HTTPException(
            400,
            detail=(
                f"Area too large. Maximum allowed bbox span is {MAX_BBOX_DEG}° × {MAX_BBOX_DEG}° "
                f"(≈20 km × 20 km). Your bbox spans {lon_span:.3f}° × {lat_span:.3f}°. "
                "Please draw a smaller rectangle."
            ),
        )

    # Warn if drawn entirely outside Gangotri region (soft check — still allow it)
    g = GANGOTRI_BBOX
    if max_lon < g[0] or min_lon > g[2] or max_lat < g[1] or min_lat > g[3]:
        # We will still attempt STAC fetch; just log the warning
        print(
            f"[predict] WARNING: bbox {bbox} is outside the Gangotri region {g}. "
            "Sentinel-1 data may still exist."
        )


def _fetch_sentinel1_for_bbox(bbox: list[float], date_range: str) -> np.ndarray:
    """
    Dynamically fetch a Sentinel-1 RTC VV scene for the given bbox and date range
    using the Microsoft Planetary Computer STAC API.

    Returns a preprocessed (H, W) float32 array normalised to [0, 1].
    """
    import pystac_client
    import stackstac
    import planetary_computer

    PC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
    DB_MIN, DB_MAX = -30.0, 0.0

    catalog = pystac_client.Client.open(PC_URL)
    search  = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=date_range,
        max_items=5,
    )
    items = list(search.items())

    if not items:
        raise HTTPException(
            503,
            detail=(
                f"No Sentinel-1 RTC scenes found for bbox {bbox} "
                f"in date range {date_range}. Try a nearby area or different dates."
            ),
        )

    items.sort(key=lambda i: i.datetime, reverse=True)
    item = items[0]

    signed_item = planetary_computer.sign(item)
    stack = stackstac.stack(
        [signed_item],
        assets=["vv"],
        bounds=bbox,
        epsg=4326,
        resolution=0.0002,   # ~22 m/px
        dtype="float64",
        rescale=False,
    )
    data = stack.compute()
    arr  = data.values[0, 0, :, :]

    # dB conversion + normalise to [0, 1]
    arr = np.where(arr <= 0, 1e-10, arr)
    arr = 10.0 * np.log10(arr)
    arr = np.clip(arr, DB_MIN, DB_MAX)
    arr = (arr - DB_MIN) / (DB_MAX - DB_MIN)
    arr = np.nan_to_num(arr, nan=0.0).astype(np.float32)

    return arr


def _crop_geotiff_to_bbox(path: Path, bbox: list[float]) -> np.ndarray:
    """
    Crop a GeoTIFF to the specified bounding box and return a float32 array.
    Falls back to the full array if the crop is empty (bbox outside raster extent).
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    with rasterio.open(str(path)) as src:
        try:
            from rasterio.windows import from_bounds
            window = from_bounds(min_lon, min_lat, max_lon, max_lat, src.transform)
            # Clamp to valid pixel range
            win_col_off = max(0, int(window.col_off))
            win_row_off = max(0, int(window.row_off))
            win_width   = min(src.width  - win_col_off, int(window.width))
            win_height  = min(src.height - win_row_off, int(window.height))

            if win_width <= 0 or win_height <= 0:
                return src.read(1).astype(np.float32)

            cropped_window = rasterio.windows.Window(win_col_off, win_row_off, win_width, win_height)
            return src.read(1, window=cropped_window).astype(np.float32)
        except Exception:
            return src.read(1).astype(np.float32)


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the Leaflet web-map frontend from static/index.html."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in static/")
    return HTMLResponse(index_path.read_text())


@app.get("/health")
async def health():
    """Liveness check."""
    return {
        "status": "ok",
        "unet_checkpoint_exists": CHECKPOINT.exists(),
        "before_tif_exists":      BEFORE_TIF.exists(),
        "after_tif_exists":       AFTER_TIF.exists(),
    }


# ---------------------------------------------------------------------------
# ENDPOINT: /predict  (Dynamic BBox inference — primary new endpoint)
# ---------------------------------------------------------------------------

@app.post("/predict")
async def predict(req: PredictRequest):
    """
    Dynamic inference endpoint.

    Flow
    ----
    1. Validate the user-drawn bounding box (max 0.2° × 0.2°).
    2a. [Preferred] Crop the pre-downloaded before/after GeoTIFFs to the BBox.
        This is fast and avoids network calls for each user click.
    2b. [Fallback] If the BBox is outside the cached data, fetch Sentinel-1
        scenes dynamically from the Microsoft Planetary Computer.
    3. Run the selected model (unet or otsu).
    4. Return a Base64 RGBA PNG + statistics as JSON.

    Response JSON
    -------------
    {
      "model":       "unet",
      "bbox":        [min_lon, min_lat, max_lon, max_lat],
      "changed_pct": 14.3,
      "image":       "data:image/png;base64,..."
    }
    """
    _validate_bbox(req.bbox)

    bbox      = req.bbox
    model_key = req.model.lower()

    # ---- Step 2a: Try cropping from cached GeoTIFFs first -----------------
    if BEFORE_TIF.exists() and AFTER_TIF.exists():
        before = _crop_geotiff_to_bbox(BEFORE_TIF, bbox)
        after  = _crop_geotiff_to_bbox(AFTER_TIF,  bbox)

        # If cropped arrays are very small (< 10px), fall back to full raster
        if before.size < 100 or after.size < 100:
            before = _load_band(BEFORE_TIF)
            after  = _load_band(AFTER_TIF)
    else:
        # ---- Step 2b: Dynamic STAC fetch -----------------------------------
        print(f"[predict] Cached GeoTIFFs not found. Fetching from Planetary Computer …")
        before = _fetch_sentinel1_for_bbox(bbox, "2023-01-01/2023-01-31")
        after  = _fetch_sentinel1_for_bbox(bbox, "2023-07-01/2023-07-31")

    # Align shapes if rasterio window rounding causes a 1-pixel discrepancy
    if before.shape != after.shape:
        from skimage.transform import resize as sk_resize
        after = sk_resize(after, before.shape, preserve_range=True).astype(np.float32)

    # ---- Step 3: Run inference ---------------------------------------------
    if model_key == "unet":
        if not _UNET_AVAILABLE:
            raise HTTPException(
                503,
                detail="U-Net module could not be imported. Check segmentation-models-pytorch install.",
            )
        if not CHECKPOINT.exists():
            raise HTTPException(
                503,
                detail=(
                    f"U-Net checkpoint not found at {CHECKPOINT}. "
                    "Train the model first: python src/train.py --data_dir data/sen1floods11"
                ),
            )
        detector  = UNetDetector(checkpoint=str(CHECKPOINT))
        result    = detector.detect(before, after)
        is_binary = False

    elif model_key == "otsu":
        result    = OtsuDetector().detect(before, after)
        is_binary = True

    else:
        raise HTTPException(400, detail=f"Unknown model '{req.model}'. Use 'unet' or 'otsu'.")

    # ---- Step 4: Build response --------------------------------------------
    changed_pct = float(
        100.0 * (result.sum() if is_binary else (result > 0.5).sum()) / result.size
    )

    return JSONResponse({
        "model":       model_key,
        "bbox":        bbox,
        "changed_pct": round(changed_pct, 2),
        "image":       _to_base64_png(result, is_binary),
    })


# ---------------------------------------------------------------------------
# ENDPOINT: /detect  (Legacy tile-based inference — kept for backward compat)
# ---------------------------------------------------------------------------

@app.post("/detect")
async def detect(req: DetectRequest):
    """
    Legacy endpoint.  Runs change detection on the full pre-loaded GeoTIFFs.
    Supports: tile='gangotri', model='otsu'|'resnet'|'mobilenet'|'unet'
    """
    if req.tile != "gangotri":
        raise HTTPException(400, detail=f"Unknown tile '{req.tile}'. Only 'gangotri' is supported.")

    before = _load_band(BEFORE_TIF)
    after  = _load_band(AFTER_TIF)

    if before.shape != after.shape:
        from skimage.transform import resize as sk_resize
        after = sk_resize(after, before.shape, preserve_range=True).astype(np.float32)

    model_key = req.model.lower()
    if model_key == "otsu":
        result, is_binary = OtsuDetector().detect(before, after), True
    elif model_key == "resnet":
        result, is_binary = ResNetDetector().detect(before, after), False
    elif model_key == "mobilenet":
        result, is_binary = MobileNetDetector().detect(before, after), False
    elif model_key == "unet":
        if not CHECKPOINT.exists():
            raise HTTPException(503, detail="U-Net checkpoint not found. Run training first.")
        result, is_binary = UNetDetector(str(CHECKPOINT)).detect(before, after), False
    else:
        raise HTTPException(400, detail=f"Unknown model '{req.model}'.")

    changed_pct = float(
        100.0 * (result.sum() if is_binary else (result > 0.5).sum()) / result.size
    )

    return JSONResponse({
        "tile":        req.tile,
        "model":       model_key,
        "changed_pct": round(changed_pct, 2),
        "bbox":        GANGOTRI_BBOX,
        "image":       _to_base64_png(result, is_binary),
    })


@app.get("/results")
async def get_results():
    """Return results.png (from evaluate.py) as a Base64 PNG, if it exists."""
    if not RESULTS_PNG.exists():
        return JSONResponse(
            status_code=404,
            content={"error": "results.png not found.", "hint": "Run `python src/evaluate.py` first."},
        )
    b64 = base64.b64encode(RESULTS_PNG.read_bytes()).decode()
    return JSONResponse({"image": f"data:image/png;base64,{b64}"})


# ---------------------------------------------------------------------------
# STARTUP
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def on_startup():
    print("\n" + "=" * 60)
    print("  SAR Glacier Change Detection — FastAPI v2.0")
    print("=" * 60)
    for label, path in [("before.tif", BEFORE_TIF), ("after.tif", AFTER_TIF), ("unet_best.pth", CHECKPOINT)]:
        exists = path.exists()
        symbol = "✓" if exists else "✗"
        size   = f"({path.stat().st_size / 1e6:.1f} MB)" if exists else "MISSING"
        print(f"  {symbol}  {label:20s}  {size}")
    print(f"\n  Open http://localhost:8000 in your browser.\n")
