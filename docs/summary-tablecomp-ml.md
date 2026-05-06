### **SAR + ML Survey Comparison Table**

| Name | Category | What it is / Task | How it works (Simple) | Data Type | Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SVM** | Classical ML | Classification | Finds a "line in the sand" to separate classes. | SAR (Hand-picked features) | [Scikit-Learn](https://scikit-learn.org/stable/modules/svm.html) |
| **Random Forest (RF)** | Classical ML | Classification / Regression | A "vote" from many decision trees to decide the result. | SAR (Texture/Backscatter) | [Scikit-Learn](https://scikit-learn.org/stable/modules/ensemble.html#random-forests) |
| **Siamese-CNN** | Deep Learning | Change Detection | Two identical "brains" compare two dates to spot differences. | Multi-temporal SAR | [GitHub Example](https://github.com/daifeng/SAR-Change-Detection) |
| **DeepLab (v3+)** | Deep Learning | Semantic Segmentation | Uses special filters to "see" both tiny details and big context. | SAR / Optical | [TensorFlow Research](https://github.com/tensorflow/models/tree/master/research/deeplab) |
| **SegFormer** | Deep Learning | Semantic Segmentation | A modern "Transformer" model that maps shapes very efficiently. | SAR / Optical | [HuggingFace](https://huggingface.co/docs/transformers/model_doc/segformer) |
| **Prithvi** | Foundation Model | General Purpose | A massive pre-trained "base brain" by NASA/IBM for Earth data. | Multi-spectral / SAR | [HuggingFace](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.56D) |
| **SatMAE** | Foundation Model | Feature Extraction | Learns by "hiding" parts of an image and guessing what’s missing. | Multi-spectral / SAR | [GitHub](https://github.com/sustainlab-group/SatMAE) |
| **Sen1Floods11** | Dataset | Flood / Water Detection | 4,831 images specifically for training water-detection models. | Sentinel-1 (SAR) & S2 | [GitHub](https://github.com/cloudtostreet/Sen1Floods11) |
| **OSCD** | Dataset | Urban Change Detection | Focuses on where cities grow or change over time. | Sentinel-1 & 2 | [IEEE Dataport](https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection) |
| **Sentinel-1** | Sensor (SAR) | Microwave Radar | Shoots radar; works at night and through heavy clouds. | SAR (Active) | [ESA Official](https://sentinel.esa.int/web/sentinel/missions/sentinel-1) |
| **Sentinel-2** | Sensor (Optical)| Camera / Light-based | Takes "regular" photos; blocked by clouds and darkness. | Optical (Passive) | [ESA Official](https://sentinel.esa.int/web/sentinel/missions/sentinel-2) |