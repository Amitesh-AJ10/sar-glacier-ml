# End-to-End SAR Glacier Melt Detection Pipeline

This document outlines the complete implementation plan for upgrading the SAR Glacier Melt pipeline. The core insight is shifting from a generic optical pre-trained model (like ResNet) to a model trained specifically on SAR physics, using water detection as a proxy for glacier melt.

## Goal Description
The objective is to build a full-stack ML geospatial application that accurately detects glacier melt in the Gangotri region. By training a U-Net on a SAR water detection dataset (Sen1Floods11) and deploying it via a FastAPI backend connected to a dynamic Leaflet.js frontend map, users will be able to draw an Area of Interest (AOI) bounding box and visualize the melt zones.

## 1. Data Strategy
- **Primary Insight:** Glacier melt involves solid ice converting to liquid water/slush, which absorbs radar and creates darker pixels in SAR imagery. A model trained to detect water in SAR will serve as an excellent proxy for detecting glacier melt.
- **Dataset:** We will use the **"Hand-Labeled" (v1.1) subset** of the **Sen1Floods11** dataset. 
  - **Size:** Exactly 446 images (512x512 pixels), split into Train (252), Validation (89), and Test (90).
  - **Content:** We will only download the S1 (Sentinel-1 SAR) imagery folder and the Labels (water masks) folder. Sentinel-2 folders will be ignored to save space and time.
  - **Metadata:** We can utilize `Sen1Floods11_Metadata.geojson` to cross-reference event locations, dates, and relative orbit numbers if needed for advanced filtering.
- **Inference Approach:** Run the trained model on a frozen (January) image and a melt season (July) image. Subtracting the January mask from the July mask will yield the melted zones.

## 2. Models & Architecture

### Baseline Model
- **Otsu Thresholding:** We will retain the existing Otsu thresholding method as a baseline control group, as it relies on the physical properties of SAR backscatter.

### Advanced Model (U-Net)
- **Architecture:** We will build a U-Net architecture using the `segmentation_models_pytorch` (SMP) library.
  - **Encoder:** A lightweight encoder (e.g., ResNet-34 or EfficientNet-B0) to keep training fast.
  - **Decoder:** Standard U-Net decoder with skip connections.
- **Training Setup:**
  - **Framework:** PyTorch, utilizing the `mps` device on your M4 Mac.
  - **Loss Function:** A combination of Dice Loss and Binary Cross Entropy (BCE) to handle class imbalance (water vs. non-water).
  - **Epochs:** 10-20 epochs for rapid iteration.
  - **Logging:** Implement CSV logging (e.g., using `pandas` or a basic CSV logger) to track training/validation loss, IoU, and F1-score per epoch.
- **Overfitting Prevention Strategy:**
  - **Dropout:** Introduce dropout layers within the encoder or bottleneck if using a custom architecture, or leverage the built-in dropout of the SMP encoder.
  - **Early Stopping:** Monitor validation loss/IoU and halt training if the metric does not improve for a set number of epochs (e.g., patience=3).
  - **Data Augmentation (Physical Only):** Apply Random Horizontal Flips, Vertical Flips, and 90-degree Rotations. **Strictly avoid** brightness, contrast, or color jittering, as modifying SAR pixel values ruins the physical radar backscatter measurements.

## 3. Backend (FastAPI)
The backend will serve as the dynamic inference engine.
- **Endpoint (`/predict`):** Receives a POST request containing bounding box coordinates `[min_lon, min_lat, max_lon, max_lat]`.
- **Data Fetching:** Utilizes `pystac_client` and `stackstac` to dynamically pull Sentinel-1 RTC imagery for the specified BBox from the Microsoft Planetary Computer for both January and July.
- **Safeguard (Bounding Box Limit):** Strictly restrict the bounding box to a maximum of **0.2° × 0.2° (roughly 20×20 km)**. If the box exceeds this, return an HTTP 400 error (`"Area too large, please draw a smaller box"`). This ensures the resulting matrix is around 2000×2000 pixels, preventing memory exhaustion.
- **Inference:** Processes the fetched data and runs it through the trained U-Net model on the fly.
- **Output:** Generates a difference mask (melt zones), converts it to a colored, transparent PNG, encodes it in Base64, and returns it to the frontend.

## 4. Frontend (Leaflet.js)
A lightweight map interface for user interaction.
- **Map Engine:** Leaflet.js with the `leaflet-draw` plugin.
- **User Flow:**
  1. The user navigates to the Gangotri region on the map.
  2. They use the draw tool to create a rectangle over an Area of Interest (enforcing the 0.2° × 0.2° limit).
  3. They click a "Run Inference" button.
  4. Javascript extracts the BBox coordinates and POSTs them to the FastAPI backend.
  5. Upon receiving the Base64 image response, the frontend overlays it precisely over the drawn rectangle using `L.imageOverlay`.

## 5. Verification Plan & Evaluation

### Quantitative Evaluation (During Training)
- Track **Intersection over Union (IoU)** and **F1-Score** on the validation/test split of the Sen1Floods11 dataset to rigorously prove the model's capability to detect SAR backscatter drops associated with water. Check CSV logs to monitor convergence.

### Qualitative Verification (Post-Training)
- **Visual Grid:** Generate a comparison grid `[Jan SAR] | [Jul SAR] | [Baseline Otsu] | [Trained U-Net]` for the Gangotri AOI to visually demonstrate the model's superiority over the baseline.
- **End-to-End Testing:** Manually draw bounding boxes of varying sizes in the frontend around the Gangotri glacier and verify that the backend successfully fetches data, runs inference, and returns a correctly aligned overlay.

## Implementation Steps
- **Step 1:** Data downloading (Sen1Floods11 Hand-Labeled subset), writing PyTorch Dataset class, building the U-Net with SMP, and starting the local `mps` training loop with Early Stopping and CSV logging.
- **Step 2:** Developing the FastAPI backend, implementing dynamic STAC data fetching with the 0.2° limit, integrating the trained U-Net weights, and testing via Postman/cURL.
- **Step 3:** Building the `index.html` frontend with Leaflet, connecting it to the backend, and handling the Base64 image overlay.
- **Step 4:** Finalizing evaluations, generating comparison visuals, and writing the technical report/documentation.
