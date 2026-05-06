# SAR Glacier Melt Detection Project Report

## Part 1: Study Notes & SAR Fundamentals

### Introduction to Remote Sensing
SAR - stands for Synthetic Aperture Radar.

As to why we need this in the first place, in many use-cases like urban planning, checking deforestation levels, flood prediction, etc. Someone has to map the extent as to how much something is happening, like how much deforestation is happening and this before used to be done manually where people would go to the places of interest and manually track that the trees have been cut and so far. This is extremely time-consuming and high-effort, to solve this problem, we started working with satellite images/radars. Coming to the recent developments since the manual checking, right now this mapping, geospatial localization can be done with the help of either Synthetic Aperture Radar or Optical Imagery.

### Optical Imagery vs. SAR (The Bat Analogy)
Optical Imagery from what I understand is the process of using light or rays that are reflected back by obstacles, things of interest. So if I had to explain this in simple -> Let’s take a smartphone camera, and you’re trying to take a photo of a flower, you will be able to take this picture only if there is light being reflected off the flower and then captured by your phone lens. Since you’ll be able to catch the various different intensity, brightness etc. Now let’s take a different case, if we are in a dark cave, and imagine you want to take a photo of a bat that you see, you will not be able to take it with your phone camera, you would need an alternative like maybe a different type of camera, something you can imaging the bat has. The bat will know that you’re since it’s using a concept called echolocation where it emits extremely high frequency waves and it’s able to track where X is based on time taken for the waves to reach the bat again after bouncing off things.

This same concept is done in Synthetic Aperture Radar. In SAR -> Microwaves are used - this also means we don’t need light. So we can use these waves and in the same way the bat tracks where the obstacles are, we can figure out where trees, water, buildings, glaciers are.

### Why "Synthetic"?
Why the word synthetic - when we need a high resolution basically the amount of detail you can catch in a certain area (pretty much like zoom - catching more amount of pixels in the same area of interest) this resolution is directly related to ratio of sensor wavelength to length of sensor antenna. For a given wavelength, the longer the antenna, the better the resolution. Taken from https://www.earthdata.nasa.gov/learn/earth-observation-data-basics/sar - From a satellite in space operating at a wavelength of about 5 cm (C-band radar), in order to get a spatial resolution of 10 m, you would need a radar antenna about 4,250 m long. (That's over 47 football fields!) - to account for this scientists came up with a technique in which a sequence of acquisitions from a shorter antenna are combined to simulate a much larger antenna, which leads to providing higher resolution data.

### Key SAR Concepts

#### Polarization
Polarization - two orientations (the way in which the waves are fired) horizontally and vertical. Horizontal -> side to side movement, vertical -> up-down movement. Basically whenever the rays are being reflected back, different objects reflect back in different ways, so based off how the reflected rays are across both these orientations on a area of interest, we can figure out the type of texture we are dealing with.

#### Incidence Angle
The satellite emitting the microwaves is not directly above the region of interest and is at an angle, this angle is used to figure out the depth or how tall a certain thing is. Imagine we take a mountain and a person(imaging this happening in a completely dark setting) and if we shoot a flashlight at the top of mountain then we can only see a triangle at the top part of mountain, but if we change the angle and view from the slant angle, then we get a sense of height of the mountain. This is basically how the incidence angle works, since the satellite looks from only one side - we might not be able to see the other side of a building let’s say so we can estimate the tallness and width based off the incidence angle concept.

#### Speckle
When these rays are emitted they are bounced off millions of obstacles/particles/objetcs and this creates noise since the waves are coming in the way of each other, this is called speckle.

#### Geometric Correction
Also one other point we have to count is that when we are using a satellite it’s looking at objects at a lean, and to be able to accurately predict the location we have to apply transformation to align with the standard map. - Called Geometric Correction.

### Selected Application Area
A couple of application areas that seem interesting to you (e.g., flood mapping, land‑cover mapping, urban change).
I was exploring the areas and the one I just felt like doing is Glacier and Ice Melting because it’s not a common escape and I would love to even explore change detection as a technique using ML frameworks.
I have worked on identification and segmentation a bit but change detection is what I could work on and learn the details on how we can implement solutions for this.
The other areas after Glacier and Ice Melting that seem interesting to work on are Maritime Surveillance (Oil Spills, Tracking Ship Movements) or Crop Monitoring where we can track plant growth cycles and health to predict yield.

---

## Part 2: SAR + ML Survey Comparison

### **SAR + ML Survey Comparison Table**

| Name | Category | What it is / Task | How it works (Simple) | Data Type | Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **SVM** | Classical ML | Classification | Finds a "line in the sand" to separate classes. | SAR (Hand-picked features) | [Scikit-Learn](https://scikit-learn.org/stable/modules/svm.html) |
| **Random Forest (RF)** | Classical ML | Classification / Regression | A "vote" from many decision trees to decide the result. | SAR (Texture/Backscatter) | [Scikit-Learn](https://scikit-learn.org/stable/modules/ensemble.html#random-forests) |
| **Siamese-CNN** | Deep Learning | Change Detection | Two identical "brains" compare two dates to spot differences. | Multi-temporal SAR | [Research Paper](https://ieeexplore.ieee.org/document/11411215) |
| **DeepLab (v3+)** | Deep Learning | Semantic Segmentation | Uses special filters to "see" both tiny details and big context. | SAR / Optical | [TensorFlow Research](https://github.com/tensorflow/models/tree/master/research/deeplab) |
| **SegFormer** | Deep Learning | Semantic Segmentation | A modern "Transformer" model that maps shapes very efficiently. | SAR / Optical | [HuggingFace](https://huggingface.co/docs/transformers/model_doc/segformer) |
| **Prithvi** | Foundation Model | General Purpose | A massive pre-trained "base brain" by NASA/IBM for Earth data. | Multi-spectral / SAR | [HuggingFace](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.56D) |
| **SatMAE** | Foundation Model | Feature Extraction | Learns by "hiding" parts of an image and guessing what’s missing. | Multi-spectral / SAR | [GitHub](https://github.com/sustainlab-group/SatMAE) |
| **Sen1Floods11** | Dataset | Flood / Water Detection | 4,831 images specifically for training water-detection models. | Sentinel-1 (SAR) & S2 | [GitHub](https://github.com/cloudtostreet/Sen1Floods11) |
| **OSCD** | Dataset | Urban Change Detection | Focuses on where cities grow or change over time. | Sentinel-1 & 2 | [IEEE Dataport](https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection) |
| **Sentinel-1** | Sensor (SAR) | Microwave Radar | Shoots radar; works at night and through heavy clouds. | SAR (Active) | [ESA Official](https://sentinel.esa.int/web/sentinel/missions/sentinel-1) |
| **Sentinel-2** | Sensor (Optical)| Camera / Light-based | Takes "regular" photos; blocked by clouds and darkness. | Optical (Passive) | [ESA Official](https://sentinel.esa.int/web/sentinel/missions/sentinel-2) |

---

## Part 3: Project Implementation Details
*(This section will be expanded with the methodology detailed in `EXPLAIN.md`, covering the Zero-Shot Transfer approach, U-Net vs Otsu trade-offs, and the FastAPI/Leaflet system architecture).*