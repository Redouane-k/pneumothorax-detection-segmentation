# Pneumothorax Detection & Segmentation Challenge — Chest X-Ray (DICOM)

## 📌 Overview

This repository contains an end-to-end Computer Vision & Deep Learning pipeline implemented in Python for automated pneumothorax detection and pixel-level segmentation on chest radiographs in DICOM format. Developed as a collaborative group project, it demonstrates a complete two-stage workflow combining a hybrid image-and-metadata classifier with a U-Net segmentation model, including RLE mask encoding and post-processing.

## 📁 Project Structure

### 1. Pneumothorax Classification (`01_classification/`)

* **Objective:** Predict the presence or absence of a pneumothorax (`1/0`) across 993 test radiographs, evaluated using Accuracy, Positive Predictive Value (PPV), and ROC-AUC.
* **Model & Pipeline (`script_classification.ipynb`):** Hybrid architecture combining a fine-tuned **DenseNet121** (ImageNet weights, last 30 layers unfrozen) with DICOM clinical metadata (patient age, sex, view position), `256x256` resolution, `MONOCHROME1` correction, stratified `80/20` split, positive class weighting (`2.5`), and validation-based threshold calibration (`0.81`).
* **Results:** Validation AUC **0.863** | Validation Accuracy **0.844** (baseline "always 0": `0.776`) | **156** positive predictions on 993 test images.
* **Context:** Collaborative Academic Data Challenge / Master 2 Health Data Intelligence

### 2. Pneumothorax Segmentation (`02_segmentation/`)

* **Objective:** Localize the pneumothorax region pixel-by-pixel by generating valid Run-Length Encoded (RLE) masks in `1024x1024` resolution, evaluated using the Dice coefficient.
* **Model & Pipeline (`script_segmentation.ipynb` → `prediction_segmentation.csv`):** Symmetric **U-Net** (`32-64-128-256`) with `BatchNormalization`, trained on positive cases only (1,958 images) for up to 15 epochs using a hybrid **BCE + Dice loss**. Cascade inference applies bilinear upsampling (`256x256 → 1024x1024`), binarization threshold (`0.45`), minimum area filtering (`800 px`), and RLE encoding.
* **Results:** Best validation Dice **0.18** (positive images only) | **149** valid RLE masks generated on 993 test images (final aggregated submission file containing `IdImage`, `Pneumothorax 1/0`, and `Mask (rle)`).
* **Context:** Collaborative Academic Data Challenge / Master 2 Health Data Intelligence

## 🛠️ Tech Stack & Libraries

* **Language:** Python
* **Data & Image Processing:** pandas, numpy, opencv-python, pydicom, tqdm
* **Evaluation & Splitting:** scikit-learn
* **Deep Learning:** TensorFlow, Keras

**Author:** Redouane Kenniche (Group Project) | Master 2 Health Data Intelligence Student
