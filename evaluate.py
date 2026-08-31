import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

# ================= CONFIG =================
IMG_SIZE = 128
BATCH_SIZE = 32

MODEL_PATH = "edge_defect_cnn_tf"
TEST_DIR = "dataset/processed/Test"
# =========================================

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully")

# ================= DATA =================
test_gen = ImageDataGenerator(rescale=1.0 / 255.0)

test_data = test_gen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False  # IMPORTANT for correct labels
)

class_names = list(test_data.class_indices.keys())
print("Classes:", class_names)

# ================= PREDICTION =================
y_true = test_data.classes

y_pred_probs = model.predict(test_data)
y_pred = np.argmax(y_pred_probs, axis=1)

# ================= METRICS =================
accuracy = accuracy_score(y_true, y_pred)
print(f"\n✅ Test Accuracy: {accuracy:.4f}")

print("\n📊 Classification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names
))

# ================= CONFUSION MATRIX =================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Wafer Defect Classification")
plt.tight_layout()
plt.show()
