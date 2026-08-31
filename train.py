import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ================= CONFIG =================
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 30

NUM_CLASSES = 8
# Classes:
# AA residues, Ball_Defects, Clean, Craters,
# Others, Particles, Scratches, flakes

TRAIN_DIR = "dataset/processed/Train"
VAL_DIR   = "dataset/processed/Validation"
# =========================================


# ================= DATA ==================
train_gen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=8,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.05,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(
    rescale=1.0 / 255.0
)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)

print("Detected classes (TRAIN):", train_data.class_indices)

val_data = val_gen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

print("Detected classes (VAL):", val_data.class_indices)


# ================= MODEL =================
def build_edge_cnn():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),

        layers.Conv2D(16, 3, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),

        layers.Conv2D(32, 3, padding="same"),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding="same"),
        layers.ReLU(),

        layers.Conv2D(64, 3, padding="same"),
        layers.ReLU(),

        layers.GlobalAveragePooling2D(),

        layers.Dense(64),
        layers.ReLU(),
        layers.Dropout(0.3),

        layers.Dense(NUM_CLASSES, activation="softmax")
    ])
    return model


model = build_edge_cnn()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",  # baseline loss
    metrics=["accuracy"]
)

model.summary()


# ================= TRAIN =================
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)


# ================= SAVE ==================
model.save("edge_defect_cnn_tf")
print("✅ Model training completed and saved as 'edge_defect_cnn_tf'")
