import tensorflow as tf
import cv2
import numpy as np
from pathlib import Path

# ================= CONFIG =================
MODEL_PATH = "dataset/processed/Test/AA residues/img_0001.jpg"
IMG_SIZE = 128

# Path to image you want to test
IMAGE_PATH = "dataset/processed/Test/Ball_Defects/orig_0008.jpg"  # 🔴 change this
# =========================================

# Class names MUST match folder names exactly (alphabetical order used by Keras)
CLASS_NAMES = [
    "AA_residues",
    "Ball_Defects",
    "Clean",
    "Craters",
    "Others",
    "Particles",
    "Scratches",
    "flakes"
]

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully")

# ================= LOAD IMAGE =================
img_path = Path(IMAGE_PATH)

if not img_path.exists():
    raise FileNotFoundError(f"❌ Image not found: {img_path}")

img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)

if img is None:
    raise ValueError("❌ Failed to read image")

# Convert to grayscale
if len(img.shape) == 3:
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Handle 16-bit TIFF images
if img.dtype != np.uint8:
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    img = img.astype(np.uint8)

# Resize
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

# Normalize
img = img.astype("float32") / 255.0

# Add batch & channel dimensions
img = np.expand_dims(img, axis=(0, -1))  # (1, 128, 128, 1)

# ================= PREDICT =================
preds = model.predict(img)[0]

pred_index = np.argmax(preds)
confidence = preds[pred_index]

# ================= OUTPUT =================
print("\n🔍 Prediction Result")
print(f"Image       : {img_path.name}")
print(f"Defect Type : {CLASS_NAMES[pred_index]}")
print(f"Confidence  : {confidence * 100:.2f}%")

print("\n📊 Top-3 Predictions:")
top3 = np.argsort(preds)[-3:][::-1]
for i in top3:
    print(f"{CLASS_NAMES[i]:15s} → {preds[i]*100:.2f}%")
