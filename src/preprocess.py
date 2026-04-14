# =============================================================
# src/preprocess.py — DeepTrace Data Preprocessing Pipeline
# =============================================================
# Handles dataset loading, augmentation, and preparation
# for the DeepFake Face Detector model.
# =============================================================

import os
import tensorflow as tf
import numpy as np

# ── Constants ────────────────────────────────────────────────
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE   = tf.data.AUTOTUNE   # Let TF decide parallelism at runtime


# ── Augmentation layer (applied only during training) ────────
# Each transform adds realistic variation so the model learns
# features that generalise rather than memorise exact pixels.
def build_augmentation_layer() -> tf.keras.Sequential:
    """
    Build a Keras Sequential augmentation pipeline.

    Techniques used
    ---------------
    - RandomFlip       : mirrors images horizontally → doubles effective data
    - RandomRotation   : ±10 % rotation → robustness to tilt
    - RandomZoom       : ±10 % zoom    → scale invariance
    - RandomBrightness : ±10 % brightness → lighting robustness

    Returns
    -------
    tf.keras.Sequential
        Augmentation model applied inline during training.
    """
    return tf.keras.Sequential([
        # Horizontal flip — faces can appear mirrored
        tf.keras.layers.RandomFlip("horizontal"),

        # Small rotation — up to ~36° (0.1 × 2π ≈ 36°)
        tf.keras.layers.RandomRotation(0.1),

        # Zoom in/out slightly
        tf.keras.layers.RandomZoom(0.1),

        # Vary brightness — handles different lighting conditions
        tf.keras.layers.RandomBrightness(0.1),
    ], name="data_augmentation")


# ── Normalisation helper ─────────────────────────────────────
def normalize(image: tf.Tensor, label: tf.Tensor):
    """
    Normalise pixel values from [0, 255] → [0, 1].

    Parameters
    ----------
    image : tf.Tensor  — raw uint8 image tensor
    label : tf.Tensor  — integer class label

    Returns
    -------
    tuple[tf.Tensor, tf.Tensor]  — (normalised image, label)
    """
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


# ── Main loader ───────────────────────────────────────────────
def load_datasets(data_dir: str):
    """
    Load, split, normalise, and optimise the face dataset.

    Expects the following directory layout::

        data_dir/
            real/   ← genuine face images
            fake/   ← deepfake face images

    Uses ``tf.keras.utils.image_dataset_from_directory`` which
    automatically assigns class labels (0 = fake, 1 = real) in
    alphabetical order and handles shuffling.

    Parameters
    ----------
    data_dir : str
        Path to the root data directory containing real/ and fake/.

    Returns
    -------
    tuple
        (train_dataset, test_dataset, class_names)
        Both datasets are normalised and prefetch-optimised.

    Raises
    ------
    FileNotFoundError
        If data_dir, real/ or fake/ sub-directories are missing.
    """
    # ── Validate paths ─────────────────────────────────────
    real_dir = os.path.join(data_dir, "real")
    fake_dir = os.path.join(data_dir, "fake")

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not os.path.isdir(real_dir):
        raise FileNotFoundError(f"'real' sub-directory not found: {real_dir}")
    if not os.path.isdir(fake_dir):
        raise FileNotFoundError(f"'fake' sub-directory not found: {fake_dir}")

    print(f"[Preprocess] Loading dataset from: {data_dir}")

    # ── Training split (80 %) ──────────────────────────────
    # image_dataset_from_directory handles shuffling & labelling
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,       # reserve 20 % for test
        subset="training",
        seed=42,                    # reproducible split
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",        # binary labels for sigmoid output
        shuffle=True,
    )

    # ── Test split (20 %) ──────────────────────────────────
    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="binary",
        shuffle=False,              # deterministic order for evaluation
    )

    class_names = train_ds.class_names
    print(f"[Preprocess] Classes detected: {class_names}")

    # ── Count samples ──────────────────────────────────────
    train_count = sum(1 for _ in train_ds.unbatch())
    test_count  = sum(1 for _ in test_ds.unbatch())
    print(f"[Preprocess] Training samples : {train_count}")
    print(f"[Preprocess] Test samples     : {test_count}")

    # ── Normalise pixel values to [0, 1] ───────────────────
    train_ds = train_ds.map(normalize, num_parallel_calls=AUTOTUNE)
    test_ds  = test_ds.map(normalize,  num_parallel_calls=AUTOTUNE)

    # ── Performance optimisation ───────────────────────────
    # cache()   : store in memory after first epoch → no re-reading disk
    # prefetch(): overlap data loading with GPU compute (AUTOTUNE picks n)
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    test_ds  = test_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, test_ds, class_names


# ── Standalone test ───────────────────────────────────────────
if __name__ == "__main__":
    try:
        train, test, classes = load_datasets("data")
        print("[Preprocess] Pipeline test PASSED ✓")
        print(f"[Preprocess] Class names: {classes}")
    except FileNotFoundError as exc:
        print(f"[Preprocess] ERROR — {exc}")
    except Exception as exc:
        print(f"[Preprocess] Unexpected error — {exc}")
