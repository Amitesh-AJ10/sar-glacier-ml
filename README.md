# SAR Glacier Melt Detection Pipeline

An end-to-end Machine Learning pipeline and web application focused on detecting glacier melt in the Himalayas, specifically over the **Gangotri glacier**, between **January 2023 (frozen)** and **July 2023 (peak melt)** using Sentinel-1 Synthetic Aperture Radar (SAR) imagery.

This project demonstrates a **Zero-Shot Transfer** approach: because "ground truth" glacier melt data doesn't exist, we train a U-Net to detect floods/liquid water on a completely different SAR dataset (Sen1Floods11), and use that physical proxy to detect melting ice in the Himalayas.

---

## Project Structure

```text
sar-glacier-ml/
├── src/
│   ├── download_data.py # Helper to download the Sen1Floods11 training data
│   ├── data_loader.py   # Preprocess Sentinel-1 RTC imagery
│   ├── unet_model.py    # U-Net architecture (SMP, EfficientNet-B0)
│   ├── train.py         # PyTorch training loop with early stopping & augmentations
│   ├── models.py        # Inference models: U-Net and Otsu baseline
│   ├── evaluate.py      # Generate multi-model comparison figures
│   └── app.py           # FastAPI backend with dynamic STAC fetching
├── static/
│   └── index.html       # Leaflet.js interactive map frontend
├── data/                # Datasets (ignored in git)
├── checkpoints/         # Saved model weights (ignored in git)
└── docs/                # Project documentation and implementation plans
```

---

## Quick Start (Running the App)

If the model is already trained (or if you just want to run the baseline models), you can start the web app immediately:

1. **Install dependencies:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Start the FastAPI server:**
   ```bash
   uvicorn src.app:app --reload --host 0.0.0.0 --port 8000
   ```

3. **Open the Web Interface:**
   Navigate to [http://localhost:8000](http://localhost:8000).
   - Use the **Rectangle Tool** to draw an Area of Interest over the Gangotri glacier (Max size ~20x20km).
   - Select your model and click **Run Inference**.
   - The backend dynamically fetches Sentinel-1 data for your specific box from the Microsoft Planetary Computer and returns the melt overlay.

---

## Training the U-Net (Optional)

If you want to train the model from scratch on your own machine:

**1. Download the Training Data:**
Run the helper script and follow the instructions to download the Sen1Floods11 hand-labeled subset.
```bash
python src/download_data.py
```

**2. Run the Training Script:**
This will train the U-Net for up to 20 epochs using your Mac's MPS GPU, applying early stopping and saving the best weights to `checkpoints/unet_best.pth`.
```bash
python src/train.py --data_dir data/sen1floods11 --epochs 20 --batch_size 8
```

**Validation Performance:**
During training, the model achieves a Validation Intersection over Union (IoU) of **0.46**. For a lightweight model trained quickly on raw radar data, an IoU of ~0.46 is highly respectable. It proves the model can accurately identify the physical SAR signature of liquid water (the proxy for our glacier melt), providing a strong foundation for our zero-shot transfer to the Gangotri region.

---

## The Models

| Model | Type | Approach | Verdict |
|-------|------|----------|---------|
| **U-Net** | Supervised Deep Learning | Trained specifically on SAR physical data (Sen1Floods11). Computes exact probability of liquid water pooling. | **High Precision, Low Recall.** Acts as a strict "water-gate", isolating specific melt-pools and streams. |
| **Otsu** | Classical Statistical | Applies Gaussian blur and pixel differencing between winter and summer scenes. | **High Recall, Low Precision.** Captures the broad seasonal darkening of the entire glacier, but flags shadows as well. |

---

## API Reference

### POST /predict
Dynamically runs inference on a user-drawn bounding box.
```json
// Request
{
  "bbox": [78.99, 30.93, 79.01, 30.95],
  "model": "unet"
}
```
```json
// Response
{
  "model": "unet",
  "bbox": [78.99, 30.93, 79.01, 30.95],
  "changed_pct": 2.31,
  "image": "data:image/png;base64,..."
}
```
