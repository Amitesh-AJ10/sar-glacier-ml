### 1. Antarctica vs. The Himalayas
*   **Antarctica:** Huge, flat, moves slowly. Good for long-term study, but hard to download data for a quick 5-hour project because the files are massive.
*   **The Himalayas (The "Third Pole"):** This is a **fantastic** use case. The Himalayas are highly dynamic. Glaciers there are melting fast, creating "Glacial Lakes" that can burst and flood villages (called GLOFs).
*   **Why SAR for Himalayas?** The Himalayas are covered in dense clouds during the monsoon season. Optical cameras are blind for months, so SAR is the *only* way to watch these glaciers melt during the summer.


### 2. The Master Prompt

I have a Machine Learning assignment to build an end-to-end SAR (Synthetic Aperture Radar) pipeline in under 5 hours. My machine is an Apple Mac M4 Pro with 24GB Unified RAM.

**My Chosen Use Case:** Glacier Change Detection in the Himalayas.
**The Goal:** Fetch two SAR images (Before and After) of a small Himalayan glacier, run two models to detect where the ice has changed/melted, and serve it on a minimal Web UI.

I need you to generate clean, modular Python code for the following structure. Do not use dummy data; we must fetch real data.

**Tech Stack:** `pystac-client`, `stackstac`, `rasterio`, `pytorch` (using `mps` device), `fastapi`, `uvicorn`, `leaflet` (for the frontend).

Please generate the code in the following 4 files:

**1. `data_loader.py`**
*   Write a script that uses Microsoft Planetary Computer's STAC API (`pystac_client`) to search the `sentinel-1-rtc` (Radiometrically Terrain Corrected) collection.
*   Define a small bounding box over a Himalayan glacier (e.g., Gangotri region: `[78.9, 30.8, 79.1, 31.0]`).
*   Fetch one image from January 2023 and one from July 2023.
*   Extract the `vh` or `vv` polarization band.
*   Convert the data to a NumPy array, apply basic normalization (convert to Decibels, clip between -30 and 0, and normalize to 0-1 range). Save them locally as `before.tif` and `after.tif` so we don't have to re-download.

**2. `models.py`**
*   **Baseline Model:** Create a class `ClassicalChangeDetector`. It takes the two numpy arrays, computes the absolute difference `abs(after - before)`, applies a Gaussian blur to reduce SAR Speckle noise, and uses Otsu's thresholding (via `skimage`) to create a binary mask of "Changed" vs "Unchanged" pixels.
*   **Advanced Model:** Create a class `DeepFeatureChangeDetector`. Use a small, pre-trained PyTorch model (like `torchvision.models.resnet18` or `mobilenet_v3_small`). Remove the classification head. Move the model to `mps` (Apple Silicon). Pass the `before` and `after` images through the encoder to extract feature maps. Calculate the cosine distance (or L2 norm) between the two feature maps to generate a "deep semantic change map", and resize it back to the original image size.

**3. `evaluate.py`**
*   Since we don't have ground-truth labels for this specific glacier, write a script that visualizes the results qualitatively.
*   It should use `matplotlib` to plot a 1x4 grid: [Before Image, After Image, Baseline Change Mask, Deep Learning Change Map].
*   Save this plot as `results.png`.

**4. `app.py` & `index.html` (Minimal Web UI)**
*   Write a lightweight `FastAPI` server.
*   It should have an endpoint `/detect` that accepts a dummy JSON payload `{"tile": "gangotri"}`.
*   When triggered, it loads `before.tif` and `after.tif`, runs the `ClassicalChangeDetector`, and returns the resulting binary mask as a base64 encoded image string.
*   Write a tiny `index.html` file with a Leaflet.js map. Include a button that says "Run Change Detection". When clicked, it calls the `/detect` endpoint and overlays the returned base64 change mask on top of the Leaflet map at the hardcoded coordinates.

Please provide the `requirements.txt` and the exact code for each file. Ensure the code is defensive (handles NaN values from STAC) and prints clear terminal logs so I know what is happening.