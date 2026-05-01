# 🧠 DigitAI – Handwritten Digit Recognition System

## 🚀 Overview

DigitAI is an end-to-end Machine Learning and Deep Learning project that recognizes handwritten digits.

The system supports:

* Image-based digit prediction
* Real-time digit drawing using mouse
* Confidence scoring with top predictions
* Model performance evaluation

---

## 🏗️ Tech Stack

* Python
* NumPy, Matplotlib
* OpenCV (for drawing UI)
* Scikit-learn (MLP model)
* TensorFlow / Keras (CNN model)

---

## 🧠 Models Used

### 🔹 MLP (Multi-Layer Perceptron)

* Used for baseline comparison
* Built using Scikit-learn

### 🔹 CNN (Convolutional Neural Network)

* Main model for digit recognition
* Achieves ~99% accuracy on MNIST dataset
* Enhanced with:

  * Data Augmentation
  * Dropout (to prevent overfitting)
  * Batch Normalization

---

## ⚙️ Features

* ✅ CNN with high accuracy (~99%)
* ✅ Data augmentation for better generalization
* ✅ Image preprocessing (blur + thresholding)
* ✅ Top-3 predictions with confidence scores
* ✅ Confusion matrix visualization
* ✅ Prediction logging system
* ✅ Interactive drawing using mouse (OpenCV UI)

---

## 📁 Project Structure

DigitAI/
│
├── digit classification.py   # Main application
├── requirements.txt
├── README.md
├── digit_model.keras         # (auto-generated after training)
├── prediction_log.txt        # (auto-generated)

---

## 🖥️ How to Run

### 1. Install dependencies

pip install -r requirements.txt

### 2. Run the project

python "digit classification.py"

---

## 🎮 Application Menu

1 → Train Models
2 → Predict Image
3 → Error Analyzer
4 → Draw Digit (Live UI)
5 → Exit

---

## ✍️ Draw Mode Controls

* Draw using mouse
* Press **P** → Predict digit
* Press **C** → Clear canvas
* Press **Q** → Exit

---

## 📊 Results

* CNN Accuracy: ~99%
* Error Rate: ~1% on MNIST dataset
* Real-time predictions supported

---

## 📌 Example Output

Prediction: 6
Confidence: 86.87%

Top Predictions:

* 6 → 86.87%
* 8 → 11.86%
* 5 → 1.12%

---

## 🔮 Future Improvements

* Web-based UI (Streamlit)
* Multi-digit recognition
* Mobile app integration
* Real-world dataset training

---

## 👨‍💻 Author

kaviya R

---

## ⭐ Note

This project demonstrates an end-to-end AI pipeline including data preprocessing, model training, evaluation, and real-time interaction.
