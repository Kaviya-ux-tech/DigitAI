# =========================================================
# HANDWRITTEN DIGIT RECOGNITION - ENHANCED AI SYSTEM
# =========================================================

import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =========================================================
# GLOBALS
# =========================================================
cnn_model = None
MODEL_PATH = "digit_model.keras"

# =========================================================
# 1. DATA
# =========================================================
def load_data():
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target
    return train_test_split(X, y, test_size=0.2, random_state=42)

# =========================================================
# 2. MLP
# =========================================================
def train_mlp(X_train, X_test, y_train, y_test):
    print("\n[MLP] Training...")
    model = MLPClassifier(hidden_layer_sizes=(128,64), max_iter=400)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\n===== MLP RESULTS =====")
    print("Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))

    cm = confusion_matrix(y_test, pred)
    plt.imshow(cm, cmap="Blues")
    plt.title("MLP Confusion Matrix")
    plt.colorbar()
    plt.show()

# =========================================================
# 3. CNN (IMPROVED)
# =========================================================
def train_cnn():
    global cnn_model

    mnist = tf.keras.datasets.mnist
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    X_train = X_train / 255.0
    X_test = X_test / 255.0

    X_train = X_train.reshape(-1,28,28,1)
    X_test = X_test.reshape(-1,28,28,1)

    # Data Augmentation
    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )
    datagen.fit(X_train)

    # Model
    cnn_model = models.Sequential([
        layers.Input(shape=(28,28,1)),

        layers.Conv2D(32,3,activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64,3,activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128,activation='relu'),
        layers.Dropout(0.5),

        layers.Dense(10,activation='softmax')
    ])

    cnn_model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])

    early_stop = EarlyStopping(patience=3, restore_best_weights=True)

    cnn_model.fit(datagen.flow(X_train, y_train),
                  epochs=15,
                  validation_data=(X_test, y_test),
                  callbacks=[early_stop])

    loss, acc = cnn_model.evaluate(X_test, y_test)

    print("\n===== CNN RESULTS =====")
    print("Accuracy:", acc)

    # Confusion Matrix
    y_pred = np.argmax(cnn_model.predict(X_test), axis=1)
    cm = confusion_matrix(y_test, y_pred)

    plt.imshow(cm, cmap="Blues")
    plt.title("CNN Confusion Matrix")
    plt.colorbar()
    plt.show()

    cnn_model.save(MODEL_PATH)
    print("[INFO] Model saved!")

# =========================================================
# LOAD MODEL
# =========================================================
def load_or_train_model():
    global cnn_model
    if cnn_model is not None:
        return

    if os.path.exists(MODEL_PATH):
        cnn_model = tf.keras.models.load_model(MODEL_PATH)
        print("[INFO] Model Loaded")
    else:
        train_cnn()

# =========================================================
# PREPROCESS (IMPROVED)
# =========================================================
def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (28,28))

    img = cv2.GaussianBlur(img, (5,5), 0)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    img = img / 255.0

    if np.mean(img) > 0.5:
        img = 1 - img

    return img.reshape(1,28,28,1), img

# =========================================================
# PREDICT (WITH LOGGING + TOP 3)
# =========================================================
def predict_image():
    load_or_train_model()

    path = input("Enter image path: ")

    img_array, img = preprocess_image(path)
    pred = cnn_model.predict(img_array)

    digit = np.argmax(pred)
    confidence = np.max(pred)*100

    print("\nPrediction:", digit)
    print("Confidence:", round(confidence,2), "%")

    print("\nTop 3 Predictions:")
    top = np.argsort(pred[0])[::-1][:3]
    for i in top:
        print(f"{i}: {pred[0][i]*100:.2f}%")

    # Logging
    with open("prediction_log.txt", "a") as f:
        f.write(f"{digit} - {confidence:.2f}%\n")

    plt.imshow(img, cmap="gray")
    plt.title(f"Digit: {digit}")
    plt.axis("off")
    plt.show()

# =========================================================
# DRAW DIGIT (NEW FEATURE 🔥)
# =========================================================
def draw_digit():
    load_or_train_model()

    canvas = np.zeros((300,300), dtype=np.uint8)

    drawing = False

    def draw(event,x,y,flags,param):
        nonlocal drawing
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                cv2.circle(canvas,(x,y),10,255,-1)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False

    cv2.namedWindow("Draw Digit")
    cv2.setMouseCallback("Draw Digit", draw)

    while True:
        cv2.imshow("Draw Digit", canvas)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('p'):  # predict
            img = cv2.resize(canvas, (28,28)) / 255.0
            img = img.reshape(1,28,28,1)

            pred = cnn_model.predict(img)
            print("Prediction:", np.argmax(pred))

        elif key == ord('c'):  # clear
            canvas[:] = 0

        elif key == ord('q'):
            break

    cv2.destroyAllWindows()

# =========================================================
# ERROR ANALYZER
# =========================================================
def error_analyzer():
    load_or_train_model()

    (_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()

    X_test = X_test / 255.0
    X_test = X_test.reshape(-1,28,28,1)

    preds = cnn_model.predict(X_test[:1000])
    wrong = sum(np.argmax(preds[i]) != y_test[i] for i in range(1000))

    print("Accuracy:", (1000-wrong)/1000)

# =========================================================
# DASHBOARD
# =========================================================
def dashboard():
    while True:
        print("\n1.Train\n2.Predict\n3.Error\n4.Draw\n5.Exit")

        choice = input("Enter: ")

        if choice == '1':
            X_train, X_test, y_train, y_test = load_data()
            train_mlp(X_train, X_test, y_train, y_test)
            train_cnn()

        elif choice == '2':
            predict_image()

        elif choice == '3':
            error_analyzer()

        elif choice == '4':
            draw_digit()

        elif choice == '5':
            break

# =========================================================
if __name__ == "__main__":
    dashboard()