# Banana Plant Disease Detection

## 📌 Project Overview

The Banana Plant Disease Detection System is a deep learning-based web application that identifies diseases in banana leaves using image classification.
This project uses a pre-trained **ResNet50 model** to accurately classify different types of banana leaf diseases and help in early detection.

---

## 🚀 Features

* Upload banana leaf images
* Detect diseases using a trained ResNet50 model
* Real-time prediction results
* User-friendly web interface
* Supports multiple disease categories

---

## 🛠 Technologies Used

* Python
* Flask Framework
* PyTorch (ResNet50)
* OpenCV / PIL (Image Processing)
* HTML, CSS
* Deep Learning (Transfer Learning using ResNet50)

---

## 📂 Project Structure

* `app.py` → Main Flask application
* `training.py` → Model training script
* `model/` → Saved ResNet50 trained model
* `static/` → uploads
* `templates/` → HTML pages
* `dataset/` → Banana leaf dataset

---

## ⚙️ Installation

1. Clone the repository:
   git clone https://github.com/your-username/Banana-Plant-Disease-Detection.git

2. Navigate to project folder:
   cd Banana-Plant-Disease-Detection

3. Install dependencies:
   pip install -r requirements.txt

4. Run the application:
   python app.py

5. Open in browser:
   http://127.0.0.1:5000/

---

## 🧠 Model Details

* Model: **ResNet50 (Pre-trained on ImageNet)**
* Technique: Transfer Learning
* Input size: 224 × 224 × 3
* Optimizer: Adam
* Loss Function: CrossEntropyLoss
* Data Augmentation: Rotation, flipping, zooming
* Fine-tuned final layers for banana disease classification

---

## 🗄 Dataset

The dataset consists of labeled banana leaf images categorized into different disease classes.
Due to large size, the dataset is not included in this repository.

---

## ❗ Note

* Model file may be large and can be excluded from GitHub
* Dataset should be added manually for training
* Ensure correct file paths in `app.py`

---

## 📸 Future Improvements

* Improve model accuracy with more data
* Add real-time camera detection
* Deploy using cloud (AWS / Render / Hugging Face)
* Mobile app integration

---


---
