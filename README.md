# Brain Tumor Classification with MobileNetV2

A deep learning model that classifies brain MRI scans into four categories using transfer learning with MobileNetV2.

## Classes

| Label | Description |
|-------|-------------|
| `glioma` | Glioma tumor |
| `meningioma` | Meningioma tumor |
| `pituitary` | Pituitary tumor |
| `notumor` | No tumor detected |

## Dataset

[Kaggle Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) — download and place the `Training/` and `Testing/` folders in the project root.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

**Train the model:**
```bash
python train.py
```
Trains for 5 epochs and saves the model as `brain_tumor_model.h5`.

**Run inference:**
```bash
python test.py
```
Loads the saved model and predicts the class of a sample image.

## Technologies

- Python
- TensorFlow / Keras
- MobileNetV2 (pretrained on ImageNet)
