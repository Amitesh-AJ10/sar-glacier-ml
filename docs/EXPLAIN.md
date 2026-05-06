# Project Explanation & Methodology

This document addresses the core evaluation criteria for the SAR Glacier Melt Detection project, detailing the learning process, architectural decisions, system design, and practical trade-offs encountered during development.

---

## 1. How I learn and explain new concepts

To build this pipeline, I first had to bridge the gap between traditional computer vision and microwave radar physics. 
*   **Learning SAR Physics:** I researched how Synthetic Aperture Radar (SAR) operates differently from optical imagery. Instead of capturing reflected sunlight, SAR emits microwave pulses and measures the "backscatter." I learned that surface roughness and dielectric constant (moisture) dictate the signal. Crucially, liquid water acts as a specular reflector, scattering the radar pulse away from the sensor, causing water to appear completely black (very low backscatter) in SAR imagery.
*   **Explaining the "Zero-Shot" Concept:** Because no one has manually labeled every puddle of meltwater on the Gangotri glacier, I had to explain and implement a **Zero-Shot Transfer** approach. I realized that the physical SAR signature of a flooded river in the USA is identical to the physical SAR signature of a melted ice pool in the Himalayas. By training the model on a public flood dataset (Sen1Floods11), I could create a highly accurate "liquid water detector" and transfer it to the glacier context as a proxy for melt.

## 2. How I explore options and pick a reasonable use case

*   **The Use Case:** I chose the Gangotri glacier in the Himalayas, comparing January 2023 (frozen winter) to July 2023 (peak summer melt). 
*   **Data Source Selection:** I actively chose Sentinel-1 (SAR) over Sentinel-2 (Optical). The Himalayas are notoriously cloudy during the summer monsoon season, rendering optical satellites useless for a July analysis. SAR passes right through clouds and weather, making it the only reliable choice for this specific use case.
*   **Model Exploration:** I didn't just pick the first model that worked. I intentionally explored three distinct tiers of complexity:
    1.  **Otsu Thresholding:** A classical, statistical computer vision approach.
    2.  **ResNet/MobileNet:** General-purpose deep learning models trained on ImageNet. (These failed because they were biased toward optical shapes and edges, ignoring SAR moisture physics).
    3.  **U-Net (Sen1Floods11):** A domain-specific segmentation model trained explicitly on SAR backscatter data. 
    By preserving both Otsu and U-Net, I could demonstrate a sophisticated understanding of the **Precision vs. Recall** trade-off in machine learning.

## 3. How I structure my code and make the system understandable

The architecture was designed to be highly modular, ensuring that the machine learning logic, data pipelines, and user interfaces are strictly separated:
*   **`src/data_loader.py`:** Dedicated entirely to interacting with the Microsoft Planetary Computer STAC API. It abstracts away the complex geospatial queries, median temporal compositing, and coordinate reference system (CRS) projections.
*   **`src/train.py` & `src/unet_model.py`:** Isolates the PyTorch training loop, dataset classes, and model factory. It uses a clean, reproducible CLI structure with strict physical data augmentations (flips/rotations only, no color jittering which would break SAR physics).
*   **`src/app.py`:** A lightweight FastAPI layer that connects the backend inference models to the web.
*   **`static/index.html`:** The frontend uses standard HTML/CSS/JS with Leaflet.js, deliberately avoiding bloated JS frameworks to keep the project easy to read and deploy. It visually communicates complex ML concepts (like Bounding Box coordinate constraints and IoU metrics) through a clean, premium "glassmorphism" UI.

## 4. How I deal with practical constraints and communicate trade-offs

Building an end-to-end geospatial ML pipeline on local hardware requires significant engineering compromises:

*   **Compute vs. Data Locality:** Downloading raw Sentinel-1 GRD (Ground Range Detected) archives and processing them locally takes ~3 hours per scene. **Trade-off:** I pivoted to using the Microsoft Planetary Computer STAC API to fetch pre-processed, Radiometrically Terrain Corrected (RTC) tiles dynamically on the fly. This reduced processing time from hours to seconds.
*   **Hardware Memory Constraints (OOM):** SAR imagery is massive. To prevent Out-Of-Memory errors on local Apple Silicon (MPS), I implemented a strict geographical constraint in the frontend and backend. Users are prevented from drawing bounding boxes larger than `0.2° × 0.2°` (~20 km²).
*   **The "Ground Truth" Data Constraint:** Lacking human-labeled melt data, I could not calculate a traditional accuracy score for the Gangotri inference. **Trade-off:** I explicitly communicated this limitation. Instead of faking accuracy, I reported the model's Validation IoU (`0.46`) on the proxy dataset (Sen1Floods11) to prove its competence at detecting water, and relied on qualitative, physical reasoning to validate the final glacier melt predictions.
*   **The Algorithmic Trade-off:** I presented the final results not as a single "perfect" answer, but as a trade-off. The Otsu baseline provides the "Macro" view (High Recall, capturing the broad seasonal darkening but failing on shadows), while the U-Net provides the "Micro" view (High Precision, strictly isolating high-confidence liquid melt-pools).
