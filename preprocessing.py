import sys
import random
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# -------------------------------------------------
# Path setup
# -------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

from src.utils.config import load_config


# -------------------------------------------------
# Helper functions
# -------------------------------------------------
def ensure_uint8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def to_grayscale(img):
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def aug_flip(img, mode):
    if mode == "h":
        return cv2.flip(img, 1)
    if mode == "v":
        return cv2.flip(img, 0)
    if mode == "hv":
        return cv2.flip(img, -1)
    return img


def aug_rotate(img, degrees):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )


def aug_brightness(img, delta):
    return ensure_uint8(img.astype(np.int16) + delta)


def aug_contrast(img, alpha):
    return ensure_uint8(img.astype(np.float32) * alpha)


def write_jpg(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


# -------------------------------------------------
# Process one class folder
# -------------------------------------------------
def process_class(
    cls_dir,
    out_cls,
    img_size,
    exts,
    target,
    overwrite,
    aug_cfg,
    seed,
    do_augment
):
    raw_files = [
        p for p in cls_dir.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    ]

    if not raw_files:
        print(f"⚠️ No images found in {cls_dir}")
        return

    if overwrite and out_cls.exists():
        for p in out_cls.glob("*.*"):
            p.unlink()

    out_cls.mkdir(parents=True, exist_ok=True)

    random.seed(seed)
    random.shuffle(raw_files)

    # 🔹 Train: cap at target
    # 🔹 Val/Test: keep ALL real images
    selected = raw_files[:target] if do_augment else raw_files

    saved = []
    print(f"\n📂 Class: {cls_dir.name} | raw={len(raw_files)}")

    for i, p in enumerate(tqdm(selected, desc=f"Processing {cls_dir.name}")):
        img = cv2.imread(str(p))
        img = to_grayscale(img)
        if img is None:
            continue

        img = resize(img, img_size)
        img = ensure_uint8(img)

        out_path = out_cls / f"img_{i:04d}.jpg"
        write_jpg(out_path, img)
        saved.append(out_path)

    # ---------------- Augmentation (TRAIN ONLY) ----------------
    if do_augment and len(saved) < target and aug_cfg.get("enabled", True):
        need = target - len(saved)
        print(f"🔧 Augmenting {cls_dir.name}: need {need}")

        base_imgs = [
            cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            for p in saved
        ]
        base_imgs = [b for b in base_imgs if b is not None]

        flip_modes = ["none"]
        if aug_cfg.get("flip_horizontal", True):
            flip_modes.append("h")
        if aug_cfg.get("flip_vertical", True):
            flip_modes.append("v")
        if "h" in flip_modes and "v" in flip_modes:
            flip_modes.append("hv")

        for i in range(need):
            img = random.choice(base_imgs).copy()

            fm = random.choice(flip_modes)
            if fm != "none":
                img = aug_flip(img, fm)

            img = aug_rotate(img, random.choice(aug_cfg["rotate_degrees"]))
            img = aug_brightness(img, random.choice(aug_cfg["brightness_delta"]))
            img = aug_contrast(img, random.choice(aug_cfg["contrast_alpha"]))

            img = resize(img, img_size)
            img = ensure_uint8(img)

            write_jpg(out_cls / f"aug_{i:04d}.jpg", img)

    print(f"✅ {cls_dir.name}: final images = {len(list(out_cls.glob('*.jpg')))}")


# -------------------------------------------------
# Main preprocessing
# -------------------------------------------------
def preprocess(config_path="./config/config.yaml"):
    cfg = load_config(config_path)

    raw_root = Path(cfg["dataset"]["raw_path"])
    out_root = Path(cfg["dataset"]["processed_path"])

    img_size = int(cfg["dataset"]["image"]["size"])
    exts = tuple(e.lower() for e in cfg["dataset"]["image"]["extensions"])

    pre = cfg["preprocessing"]
    target = int(pre["target_per_class"])
    overwrite = bool(pre["overwrite"])
    seed = int(pre["seed"])
    aug_cfg = pre["augment"]

    print(f"✅ RAW:       {raw_root.resolve()}")
    print(f"✅ PROCESSED: {out_root.resolve()}")
    print(f"✅ size={img_size} | target(train)={target}")

    splits = ["Train", "Validation", "Test"]

    for split in splits:
        split_dir = raw_root / split
        if not split_dir.exists():
            print(f"⚠️ Missing split folder: {split}")
            continue

        print(f"\n📦 Processing split: {split}")

        for cls_dir in split_dir.iterdir():
            if not cls_dir.is_dir():
                continue

            process_class(
                cls_dir=cls_dir,
                out_cls=out_root / split / cls_dir.name,
                img_size=img_size,
                exts=exts,
                target=target,
                overwrite=overwrite,
                aug_cfg=aug_cfg,
                seed=seed,
                do_augment=(split == "Train")  # ✅ KEY FIX
            )

    print("\n✅ Preprocessing complete (Train augmented, Val/Test real-only).")


# -------------------------------------------------
if __name__ == "__main__":
    preprocess()
