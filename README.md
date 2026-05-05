# SAR Glacier Change Detection

End-to-end ML pipeline for detecting glacier melt in the Himalayas using Sentinel-1 SAR imagery.

**Use case:** Detect where the Gangotri glacier changed between **January 2023** (frozen) and **July 2023** (peak melt) using three change-detection approaches.

---

## Project Structure

```
sar-glacier-ml/
├── src/
│   ├── data_loader.py   # Download & preprocess Sentinel-1 RTC imagery
│   ├── models.py        # Otsu, ResNet-18, MobileNetV3 change detectors
│   ├── evaluate.py      # Generate multi-model comparison figure
│   └── app.py           # FastAPI backend serving the web UI
├── static/
│   └── index.html       # Leaflet.js web map frontend
├── data/                # Auto-created; stores before.tif / after.tif
├── docs/
│   ├── ASSIGNMENT.md
│   ├── report.md
│   ├── initial.md
│   └── tradeoff.md
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone the repo and enter the directory
git clone https://github.com/Amitesh-AJ10/sar-glacier-ml && cd sar-glacier-ml

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Pipeline

### Step 1 — Download SAR Data
```bash
python src/data_loader.py
```
This queries Microsoft Planetary Computer for Sentinel-1 RTC scenes over the Gangotri region, preprocesses them (dB conversion + normalisation), and saves `data/before.tif` and `data/after.tif`.
**Takes ~1–2 min** (network-dependent). Files are cached — re-running skips the download.

### Step 2 — Run Evaluation (optional but recommended)
```bash
python src/evaluate.py
```
Runs all three models and saves a **1×5 comparison figure** as `results.png`:

```
[ Before ] [ After ] [ Otsu Mask ] [ ResNet-18 ] [ MobileNetV3 ]
```

### Step 3 — Start the Web Server
```bash
uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
```

### Step 4 — Open the Web Map
Navigate to **http://localhost:8000** in your browser.

- Select a detection model from the sidebar.
- Click **"Run Change Detection"**.
- The change mask is overlaid on the Leaflet map in real time.
- Click **"Load results.png"** to see the full multi-model comparison.

---

## Models

| Model | Type | Speed | Notes |
|-------|------|-------|-------|
| **Otsu Thresholding** | Classical | < 1 s | Difference image + Gaussian blur + automatic threshold |
| **ResNet-18** | Deep Learning | ~3–5 s on MPS | Pre-trained encoder; cosine distance of feature maps |
| **MobileNetV3-Small** | Deep Learning | ~1–2 s on MPS | Lightweight encoder; same strategy as ResNet-18 |

All models are **unsupervised** — no labelled glacier masks are required.

---

## API Reference

### `POST /detect`
```json
{ "tile": "gangotri", "model": "otsu" }
// model options: "otsu" | "resnet" | "mobilenet"
```
Returns:
```json
{
  "tile": "gangotri",
  "model": "otsu",
  "changed_pct": 14.3,
  "bbox": [78.9, 30.8, 79.1, 31.0],
  "image": "data:image/png;base64,..."
}
```

### `GET /results`
Returns the `results.png` evaluation figure as a Base64 PNG.

---

## Trade-offs & Known Limitations

See [`docs/tradeoff.md`](docs/tradeoff.md) for a full discussion.  Key points:
- Using **Planetary Computer RTC** instead of raw Sentinel-1 GRD saves ~3 hours of preprocessing.
- No ground-truth labels → evaluation is **qualitative only**.
- Deep models use **ImageNet features** (trained on natural images), which transfer imperfectly to SAR.
