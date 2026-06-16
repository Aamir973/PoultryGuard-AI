# 🐔 PoultryGuard AI - Chicken Disease Classification

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?style=for-the-badge&logo=tensorflow)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?style=for-the-badge&logo=streamlit)
![Accuracy](https://img.shields.io/badge/Accuracy-98.48%25-brightgreen?style=for-the-badge)

**AI-Powered Deep Learning application for early chicken disease detection using VGG16**

</div>

---

## 📖 Overview

PoultryGuard AI is a Deep Learning-powered application designed to assist poultry farmers in **early disease detection**. Using a **VGG16 model** trained on over **8,500 fecal images**, the system classifies samples into four categories with **98.48% accuracy**.

---

## 🖥️ App Screenshots

### Dashboard
![Dashboard](images/1.jpeg)

### Disease Detection - Healthy Result
![Healthy Detection](images/3.jpeg)

### Disease Detection - Coccidiosis Detected
![Coccidiosis Detection](images/4.jpeg)

### Low Confidence Warning
![Low Confidence](images/5.jpeg)

### About Page
![About](images/2.jpeg)

---

## 📊 Model Performance

### Training Visualizations
![Training Graphs](images/9.png)

### Confusion Matrix
![Confusion Matrix](images/6.png)

### Per-Class Accuracy
![Per Class Accuracy](images/7.png)

### Prediction Confidence Distribution
![Prediction Confidence](images/8.png)

---

## 🎯 Supported Classes

| Class | Type | Description |
|-------|------|-------------|
| ✅ **Healthy** | Normal | No disease markers detected |
| 🔴 **Coccidiosis** | Parasitic | Intestinal parasite infection |
| 🔴 **Salmonella** | Bacterial | Bacterial infection |
| ⚠️ **Negative** | Invalid | Background/non-fecal images |

---

## ✨ Features

- 🤖 **Automated Diagnosis** — Upload an image and get results in seconds
- 🔍 **Smart Crop** — Automatically focuses on the center of the image to handle background noise
- 📊 **Confidence Scoring** — Alerts users if the model is unsure (< 70% confidence)
- 💊 **Veterinary Recommendations** — Provides immediate treatment suggestions based on detected disease
- 🌙 **Dark Mode UI** — Professional, eye-friendly interface

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| Deep Learning | TensorFlow / Keras (VGG16 Transfer Learning) |
| Frontend | Streamlit |
| Image Processing | Pillow (PIL) |
| Visualization | Matplotlib, Seaborn |
| Language | Python 3.10 |

---

## 📈 Model Performance Results

| Metric | Score |
|--------|-------|
| Validation Accuracy | **98.48%** |
| Precision | **98.6%** |
| Recall | **98.4%** |
| Training Phases | 2 (Transfer Learning + Fine-Tuning) |
| Total Images | ~8,500 |

### Per-Class Accuracy
| Class | Accuracy |
|-------|----------|
| Coccidiosis | 99.1% |
| Healthy | 98.4% |
| Negative | 99.4% |
| Salmonella | 94.1% |

---

## 🚀 How to Run Locally

### Step 1 — Clone the Repository
```bash
git clone https://github.com/Aamir973/PoultryGuard-AI.git
cd PoultryGuard-AI
```

### Step 2 — Create a Virtual Environment
```bash
python -m venv env
env\Scripts\activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Add the Model File
Place the `phase2_best_model.keras` file in the root project folder.
> 📥 Download the model from: [Google Drive Link](#) *(update this link)*

### Step 5 — Run the App
```bash
streamlit run app.py
```

✅ The app will open automatically at `http://localhost:8501`

---

## 📁 Project Structure

```
PoultryGuard-AI/
│
├── app.py                        # Main Streamlit application
├── requirements.txt              # Python dependencies
├── class_indices.json            # Class label mappings
├── phase2_best_model.keras       # Trained VGG16 model (download separately)
│
├── screenshots/                  # App & performance screenshots
│   ├── 1.jpeg                    # Dashboard
│   ├── 2.jpeg                    # About page
│   ├── 3.jpeg                    # Healthy detection
│   ├── 4.jpeg                    # Coccidiosis detection
│   ├── 5.jpeg                    # Low confidence warning
│   ├── 6.png                     # Confusion matrix
│   ├── 7.png                     # Per-class accuracy
│   ├── 8.png                     # Prediction confidence
│   └── 9.png                     # Training visualizations
│
├── CONFUSION_MATRIXS.png
├── PRE_CLASS_ACCURACY.png
├── TRAINING_VISUALIZATIONS.png
└── predictioon_graphs.png
```

---

## ⚠️ Requirements

- Python 3.10+
- TensorFlow 2.x
- Streamlit
- 4GB+ RAM recommended
- GPU optional (CPU works fine for inference)

---

## 👨‍💻 Author

**Aamir**
- GitHub: [@Aamir973](https://github.com/Aamir973)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).