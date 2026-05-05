"""
data_loader.py
==============
Phase 1 of the SAR Glacier Change Detection Pipeline.

Responsible for:
  - Connecting to Microsoft Planetary Computer's STAC API.
  - Searching the `sentinel-1-rtc` collection for two time windows over
    the Gangotri glacier in the Himalayas (winter "before" and summer "after").
  - Downloading the VV polarization band for each scene.
  - Preprocessing: converting raw backscatter to Decibels, clipping
    to a useful range, normalising to [0, 1], and handling NaN values.
  - Saving the two processed arrays as GeoTIFFs (`before.tif` / `after.tif`)
    so downstream scripts can load them without re-downloading.

Run this script once before running evaluate.py or starting app.py:
    python src/data_loader.py
"""

import os
import math
import numpy as np
import rasterio
from rasterio.transform import from_bounds
import pystac_client
import stackstac
import planetary_computer
import warnings

warnings.filterwarnings("ignore")  # suppress noisy GDAL/rasterio warnings

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# Bounding box for the Gangotri glacier region (Uttarakhand, India).
# Format: [min_lon, min_lat, max_lon, max_lat]
# This small window keeps the data manageable (roughly 22 x 22 km tile).
BBOX = [78.9, 30.8, 79.1, 31.0]

# "Before" scene: January 2023 — glacier is frozen, maximum ice extent.
BEFORE_DATE_RANGE = "2023-01-01/2023-01-31"

# "After" scene: July 2023 — peak melt season, ablation at its highest.
AFTER_DATE_RANGE = "2023-07-01/2023-07-31"

# SAR polarization band to use.
# VV (Vertical transmit, Vertical receive) is sensitive to surface roughness
# and is well-suited for detecting changes in glacier surface texture.
POLARIZATION = "vv"

# Decibel normalisation range.  Typical Sentinel-1 land backscatter sits
# between -30 dB (very smooth/water) and 0 dB (rough/built-up).
DB_MIN = -30.0
DB_MAX = 0.0

# Output folder for the processed GeoTIFF files.
OUTPUT_DIR = "data"

# Microsoft Planetary Computer STAC endpoint (no sign-in key needed for search).
PLANETARY_COMPUTER_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def _linear_to_db(arr: np.ndarray) -> np.ndarray:
    """
    Convert linear-scale SAR backscatter values to Decibel (dB) scale.

    SAR data is often stored as linear power values.  Working in dB makes
    the dynamic range more interpretable and compresses extreme values.
    Formula: dB = 10 * log10(linear)

    Very small or negative values (no-data / shadow) would produce -inf in
    log space, so we clip them to a tiny positive floor before taking the log.
    """
    arr = np.where(arr <= 0, 1e-10, arr)  # guard against log(0)
    return 10.0 * np.log10(arr)


def _normalise(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """
    Clip `arr` to [vmin, vmax] and scale linearly to [0, 1].

    Any NaN values that made it through are replaced with 0 (background).
    """
    arr = np.clip(arr, vmin, vmax)          # throw away extreme outliers
    arr = (arr - vmin) / (vmax - vmin)      # min-max normalisation
    arr = np.nan_to_num(arr, nan=0.0)       # replace remaining NaNs
    return arr.astype(np.float32)


def _save_geotiff(array: np.ndarray, path: str, bbox: list) -> None:
    """
    Save a 2-D float32 array as a single-band GeoTIFF with a simple
    geographic transform derived from the bounding box.

    We use EPSG:4326 (WGS-84 latitude/longitude) so the result can be
    draped directly onto a web map without any reprojection.
    """
    height, width = array.shape

    # Build an affine transform: maps pixel (row, col) → (lat, lon).
    transform = from_bounds(
        west=bbox[0], south=bbox[1],
        east=bbox[2], north=bbox[3],
        width=width, height=height
    )

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with rasterio.open(
        path,
        mode="w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,            # single band
        dtype="float32",
        crs="EPSG:4326",    # WGS-84
        transform=transform,
        compress="lzw",     # lossless compression keeps files small
    ) as dst:
        dst.write(array, 1)

    print(f"  ✓ Saved → {path}  ({width}×{height} px)")


# ---------------------------------------------------------------------------
# MAIN DATA FETCHING FUNCTION
# ---------------------------------------------------------------------------

def fetch_and_save(date_range: str, label: str, output_path: str) -> None:
    """
    Search the Planetary Computer for Sentinel-1 RTC scenes that overlap
    the configured bounding box and fall within `date_range`, then
    download the VV band, preprocess it, and save as a GeoTIFF.

    Parameters
    ----------
    date_range  : ISO 8601 interval string, e.g. "2023-01-01/2023-01-31"
    label       : Human-readable name shown in terminal logs ("before" / "after")
    output_path : Destination path for the GeoTIFF file
    """

    print(f"\n[{label.upper()}]  Searching Planetary Computer …")
    print(f"  Date range : {date_range}")
    print(f"  BBox       : {BBOX}")
    print(f"  Collection : sentinel-1-rtc  |  Band: {POLARIZATION.upper()}")

    # -----------------------------------------------------------------------
    # 1. STAC SEARCH
    # Open the STAC catalog and search for items.  The Planetary Computer
    # hosts Sentinel-1 RTC scenes as cloud-optimised GeoTIFFs (COG).
    # -----------------------------------------------------------------------
    catalog = pystac_client.Client.open(PLANETARY_COMPUTER_URL)

    search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=BBOX,
        datetime=date_range,
        max_items=5,        # we only need one good scene; grab a few to pick the cleanest
    )

    items = list(search.items())

    if not items:
        raise RuntimeError(
            f"No Sentinel-1 RTC scenes found for {label} in the date range "
            f"{date_range} over BBOX {BBOX}.\n"
            "Try widening the date range or checking the Planetary Computer catalogue."
        )

    print(f"  Found {len(items)} scene(s).  Using the most recent …")

    # Sort by date descending and take the first (most recent) item.
    items.sort(key=lambda i: i.datetime, reverse=True)
    item = items[0]
    print(f"  Scene date : {item.datetime.date()}  |  ID: {item.id}")

    # -----------------------------------------------------------------------
    # 2. LOAD DATA WITH STACKSTAC
    # stackstac builds a lazy Dask/xarray DataArray on top of the COG asset.
    # We request only the VV band to minimise network traffic.
    # -----------------------------------------------------------------------
    print("  Signing STAC item with Planetary Computer token …")
    signed_item = planetary_computer.sign(item)

    print("  Loading data via stackstac …")

    stack = stackstac.stack(
        [signed_item],
        assets=[POLARIZATION],   # only VV band
        bounds=BBOX,              # clip to our area of interest
        epsg=4326,                # keep in WGS-84
        resolution=0.0002,        # ~22 m/px in degrees; keeps array manageable
        dtype="float64",
        rescale=False,
    )

    # Compute the lazy array eagerly — this triggers the actual HTTP download.
    # The shape is (time=1, band=1, height, width).
    print("  Downloading tiles … (this may take 30–90 seconds) …")
    data = stack.compute()

    # -----------------------------------------------------------------------
    # 3. EXTRACT THE 2-D ARRAY
    # Remove the time and band dimensions; we end up with (height, width).
    # -----------------------------------------------------------------------
    arr = data.values[0, 0, :, :]   # shape: (H, W)
    print(f"  Raw array shape : {arr.shape}  dtype: {arr.dtype}")
    print(f"  Raw value range : min={np.nanmin(arr):.4f}  max={np.nanmax(arr):.4f}")

    # -----------------------------------------------------------------------
    # 4. PREPROCESSING
    # Step A: Convert linear backscatter → Decibels
    # Step B: Clip to physically meaningful range [DB_MIN, DB_MAX]
    # Step C: Normalise to [0, 1]
    # Step D: Replace any residual NaNs with 0
    # -----------------------------------------------------------------------
    print("  Preprocessing …")
    arr_db = _linear_to_db(arr)
    arr_norm = _normalise(arr_db, DB_MIN, DB_MAX)

    print(f"  After dB + norm: min={arr_norm.min():.4f}  max={arr_norm.max():.4f}")
    nan_pct = 100.0 * np.isnan(arr_db).sum() / arr_db.size
    print(f"  NaN pixels replaced: {nan_pct:.1f}%")

    # -----------------------------------------------------------------------
    # 5. SAVE TO GEOTIFF
    # -----------------------------------------------------------------------
    _save_geotiff(arr_norm, output_path, BBOX)


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  SAR Glacier Change Detection — Data Loader")
    print("=" * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    before_path = os.path.join(OUTPUT_DIR, "before.tif")
    after_path  = os.path.join(OUTPUT_DIR, "after.tif")

    # Only re-download if the files are missing (saves time on repeated runs).
    if os.path.exists(before_path) and os.path.exists(after_path):
        print("\n✓ Data files already exist.  Delete them to re-download.")
    else:
        fetch_and_save(BEFORE_DATE_RANGE, "before", before_path)
        fetch_and_save(AFTER_DATE_RANGE,  "after",  after_path)

    print("\n✓ Data loading complete.  Both GeoTIFFs are ready in ./data/")
    print("  Next step → run:  python src/evaluate.py")
