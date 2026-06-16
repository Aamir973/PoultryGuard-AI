🐔 PoultryGuard AI - Chicken Disease Classification

📖 Overview

PoultryGuard AI is a Deep Learning-powered application designed to assist poultry farmers in early disease detection. Using a VGG16 model trained on over 8,500 fecal images, the system classifies samples into four categories with 98.48% accuracy.

🎯 Supported Classes

Coccidiosis (Parasitic disease)

Salmonella (Bacterial infection)

Healthy (Normal sample)

Negative (Invalid images/Background noise)

✨ Features

Automated Diagnosis: Upload an image and get results in seconds.

Smart Crop: Automatically focuses on the center of the image to handle background noise (perfect for Google/Internet images).

Confidence Scoring: Alerts users if the model is unsure (< 70% confidence).

Veterinary Recommendations: Provides immediate treatment suggestions based on the detected disease.

Dark Mode UI: Professional, eye-friendly interface for easy usage.

🛠️ Tech Stack

Deep Learning: TensorFlow / Keras (VGG16 Transfer Learning)

Frontend: Streamlit

Image Processing: Pillow (PIL), OpenCV logic

Visualization: Matplotlib, Seaborn

🚀 How to Run Locally

Clone the Repository

git clone [https://github.com/YOUR-USERNAME/Chicken-Disease-App.git](https://github.com/YOUR-USERNAME/Chicken-Disease-App.git)
cd Chicken-Disease-App


Create a Virtual Environment

python -m venv env
env\Scripts\activate


Install Dependencies

pip install -r requirements.txt


Run the App

streamlit run app.py


📊 Model Performance

The model was trained in two phases (Transfer Learning + Fine-Tuning).

Validation Accuracy: 98.48%

Precision: 98.6%

Recall: 98.4%

