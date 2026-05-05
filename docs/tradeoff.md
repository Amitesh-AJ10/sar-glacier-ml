# Practical Constraints and Trade-offs

## 1. Time Constraints (5-hour limit)
- **Trade-off:** I have limited the scope to a specific small region (Gangotri glacier in the Himalayas) and a specific timeframe (Jan vs Jul 2023) rather than building a scalable ingestion pipeline for the whole globe.
- **Trade-off:** Instead of training a model from scratch which would take too long, I am using a dual approach: a fast, classical baseline (Otsu's thresholding) and an unsupervised deep learning approach using a pre-trained feature extractor (ResNet/MobileNet) to find semantic differences.

## 2. Data Constraints
- **Trade-off:** Instead of downloading massive Sentinel-1 GRD raw archives and processing them locally with SNAP, I chose to use Microsoft Planetary Computer's STAC API for Sentinel-1 RTC (Radiometrically Terrain Corrected) data. RTC is already preprocessed, saving time and storage.
- **Trade-off:** Only working with `vh` or `vv` polarization instead of full dual-pol to keep memory usage and processing complexity down.

## 3. Compute Constraints (Apple Mac M4 Pro, 24GB Unified RAM)
- **Trade-off:** Although Apple Silicon is powerful, we need to ensure the PyTorch deep learning models are moved to the `mps` device for hardware acceleration.
- **Trade-off:** Image processing in memory for the classical pipeline could be a bottleneck if images are too large. I will ensure data is clipped to a small bounding box and heavily downsampled if necessary.

## Major Issues Anticipated
- **Speckle Noise:** SAR data is inherently noisy. Classical difference imaging might yield salt-and-pepper noise. A Gaussian blur is applied to mitigate this, but finding the right sigma value is tricky.
- **Data Availability:** There might be NaN values or missing tiles from the STAC API for the exact coordinates. Defensive programming will be necessary to handle NaN values using masking or imputation.
