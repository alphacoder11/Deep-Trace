# 🔍 DeepTrace — Deepfake Face Detector

> AI-powered deepfake detection using **EfficientNetB0 Transfer Learning** + fine-tuning.  
> Built with TensorFlow 2.12 and Streamlit.

---

## 📁 Folder Structure

```
deepfake-detector/
├── data/
│   ├── real/          ← place real face images here
│   └── fake/          ← place fake/deepfake images here
├── src/
│   ├── preprocess.py  ← dataset loading + augmentation pipeline
│   ├── train.py       ← two-phase training (transfer learning + fine-tuning)
│   ├── evaluate.py    ← metrics, confusion matrix, ROC curve, history plot
│   └── predict.py     ← single-image inference helper
├── model/             ← saved model + evaluation graphs (auto-created)
├── app.py             ← Streamlit dark-themed UI
├── run.py             ← one-command full pipeline launcher
└── requirements.txt
```

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

Download the **140k Real and Fake Faces** dataset from Kaggle:  
https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

Place images in:
```
data/real/   ← real face images
data/fake/   ← AI-generated / deepfake images
```

### 3. Train the model

```bash
python run.py
```

This will:
- Train Phase 1 (5 epochs, frozen base)
- Train Phase 2 (15 epochs, fine-tuned last 20 layers)
- Save the model to `model/deepfake_model.h5`
- Generate all evaluation graphs in `model/`
- Print the classification report

### 4. Launch the UI

```bash
streamlit run app.py
```

Then open your browser at **http://localhost:8501**

---

## 🧠 ML Techniques Used

| Technique | Details |
|---|---|
| **Transfer Learning** | EfficientNetB0 pretrained on ImageNet |
| **Fine-Tuning** | Phase 1: frozen base · Phase 2: unfreeze last 20 layers |
| **Data Augmentation** | Flip, Rotation, Zoom, Brightness |
| **Regularisation** | L2 on Dense layers + Dropout(0.4, 0.3) |
| **Batch Normalisation** | After GlobalAveragePooling2D |
| **Early Stopping** | patience=5, restore best weights |
| **LR Scheduling** | ReduceLROnPlateau · factor=0.2, patience=3 |
| **Model Checkpointing** | Saves best val_accuracy checkpoint per phase |

---

## 📊 Evaluation Outputs

| File | Description |
|---|---|
| `model/confusion_matrix.png` | True/False Positive/Negative heatmap |
| `model/roc_curve.png` | ROC curve with AUC score |
| `model/training_history.png` | Loss + Accuracy per epoch |

---

## 🖥️ UI Features

- Dark themed interface
- Upload any face image (JPG/PNG/WEBP)
- **REAL ✅** or **DEEPFAKE 🚨** verdict
- Confidence % with progress bar
- Risk meter: Low / Medium / High
- Analysis breakdown: Skin Texture · Edge Sharpness · Face Symmetry
- Embedded evaluation graphs (Confusion Matrix, ROC, Training History)

---

## ⚙️ Requirements

```
tensorflow==2.12.0
streamlit==1.24.0
opencv-python==4.7.0.72
numpy==1.23.5
matplotlib==3.7.1
seaborn==0.12.2
scikit-learn==1.2.2
Pillow==9.5.0
```

Python 3.9 compatible.
