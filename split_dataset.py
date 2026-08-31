import os
import shutil
import random

# ================= CONFIG =================
SOURCE_DIR = "Dataset2"      # existing folder (lowercase)
TARGET_DIR = "Dataset3"      # new folder to be created

TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

random.seed(42)
# =========================================

def make_dir(path):
    os.makedirs(path, exist_ok=True)

if not os.path.exists(SOURCE_DIR):
    print(f"❌ SOURCE DIR NOT FOUND: {SOURCE_DIR}")
    exit()

classes = [d for d in os.listdir(SOURCE_DIR)
           if os.path.isdir(os.path.join(SOURCE_DIR, d))]

print("Detected classes:", classes)

for cls in classes:
    cls_path = os.path.join(SOURCE_DIR, cls)

    images = [f for f in os.listdir(cls_path)
              if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp','.tif','tiff'))]

    if len(images) == 0:
        print(f"⚠ No images found in class: {cls}")
        continue

    random.shuffle(images)

    total = len(images)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    split_map = {
        "Train": images[:train_end],
        "Validation": images[train_end:val_end],
        "Test": images[val_end:]
    }

    for split, split_images in split_map.items():
        split_dir = os.path.join(TARGET_DIR, split, cls)
        make_dir(split_dir)

        for img in split_images:
            src = os.path.join(cls_path, img)
            dst = os.path.join(split_dir, img)
            shutil.copy2(src, dst)

    print(
        f"{cls}: Total={total} | "
        f"Train={len(split_map['Train'])}, "
        f"Val={len(split_map['Validation'])}, "
        f"Test={len(split_map['Test'])}"
    )

print("\n✅ Dataset split completed successfully.")
print("New dataset created at:", TARGET_DIR)
