# =============================================================
# src/predict.py — DeepTrace Single-Image Inference
# =============================================================
# Loads the trained model and runs prediction on a single
# face image, returning a label, confidence, and a dict of
# heuristic analysis scores used by the Streamlit UI.
# =============================================================

import os
import sys
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

# ── Paths ─────────────────────────────────────────────────────
MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "deepfake_model.h5")

IMAGE_SIZE = (224, 224)
THRESHOLD  = 0.5   # probability above which we classify as REAL


# ── Model singleton ───────────────────────────────────────────
_model_cache: tf.keras.Model | None = None

def get_model() -> tf.keras.Model:
    """
    Load (and cache) the trained DeepTrace model.

    Uses a module-level cache so the model is loaded from disk
    only once per process — important for the Streamlit app which
    re-runs the script on every user interaction.

    Returns
    -------
    tf.keras.Model

    Raises
    ------
    FileNotFoundError  if the model .h5 file is missing.
    """
    global _model_cache
    if _model_cache is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Trained model not found at '{MODEL_PATH}'. "
                "Please run python src/train.py first."
            )
        print(f"[Predict] Loading model from {MODEL_PATH} …")
        _model_cache = tf.keras.models.load_model(MODEL_PATH)
    return _model_cache


# ── Image preprocessing ───────────────────────────────────────
def preprocess_image(image_input) -> np.ndarray:
    """
    Convert any image input to a normalised model-ready tensor.

    Accepted input types
    --------------------
    - str / os.PathLike  : file path to JPEG/PNG
    - PIL.Image.Image    : already-opened PIL image
    - np.ndarray         : raw pixel array (H, W, C)

    Processing steps
    ----------------
    1. Convert to RGB (drops alpha channel if present)
    2. Resize to 224 × 224
    3. Normalise pixels to [0, 1]
    4. Add batch dimension → shape (1, 224, 224, 3)

    Parameters
    ----------
    image_input : str | PIL.Image | np.ndarray

    Returns
    -------
    np.ndarray — shape (1, 224, 224, 3), dtype float32
    """
    try:
        # ── Load into PIL ──────────────────────────────────
        if isinstance(image_input, (str, os.PathLike)):
            pil_img = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            pil_img = image_input
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input)
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")

        # ── Normalise colour mode ──────────────────────────
        pil_img = pil_img.convert("RGB")

        # ── Resize ────────────────────────────────────────
        pil_img = pil_img.resize(IMAGE_SIZE, Image.LANCZOS)

        # ── To float32 and normalise ───────────────────────
        arr = np.array(pil_img, dtype=np.float32) / 255.0

        # ── Add batch dimension ────────────────────────────
        arr = np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)

        return arr

    except Exception as exc:
        raise ValueError(f"[Predict] Image preprocessing failed: {exc}") from exc


# ── Analysis scores ───────────────────────────────────────────
def compute_analysis_scores(image_input) -> dict:
    """
    Compute lightweight heuristic analysis scores for display in the UI.

    These are NOT the model's internal features — they are simple
    classical-CV metrics that give the user an intuitive breakdown.

    Scores (all in [0, 100])
    ------------------------
    skin_texture  : Local Binary Pattern variance → measures micro-texture
                    richness.  Deepfakes often have smoother, blended skin.
    edge_sharpness: Laplacian variance → measures high-frequency content.
                    Deepfakes sometimes have blurred boundaries.
    symmetry      : Mirror-flip correlation of the face.
                    Deepfakes can over-symmetrise, real faces are slightly
                    asymmetric — this captures both directions.

    Parameters
    ----------
    image_input : str | PIL.Image | np.ndarray

    Returns
    -------
    dict  {'skin_texture': float, 'edge_sharpness': float, 'symmetry': float}
    """
    try:
        # Load as numpy uint8
        if isinstance(image_input, (str, os.PathLike)):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert("RGB")
        else:
            pil_img = Image.fromarray(image_input).convert("RGB")

        pil_img = pil_img.resize(IMAGE_SIZE)
        img_np  = np.array(pil_img, dtype=np.uint8)
        gray    = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)

        # ── Skin texture (LBP approximation via local std dev) ──
        # Divide into 8×8 blocks and compute std per block
        h, w = gray.shape
        block = 28   # 224 / 8 = 28
        stds  = []
        for r in range(0, h - block + 1, block):
            for c in range(0, w - block + 1, block):
                stds.append(gray[r:r+block, c:c+block].std())
        # Map mean std (typical range 0-60) to 0-100
        skin_score = float(np.clip(np.mean(stds) / 60.0 * 100, 0, 100))

        # ── Edge sharpness (Laplacian variance) ────────────────
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        # Typical blurry ≈ 0-50, sharp ≈ 100-2000+; use log scale
        edge_score = float(np.clip(np.log1p(lap_var) / np.log1p(1500) * 100, 0, 100))

        # ── Symmetry score ──────────────────────────────────────
        flipped     = cv2.flip(gray, 1)
        correlation = np.corrcoef(gray.flatten(), flipped.flatten())[0, 1]
        # High correlation can indicate over-symmetric deepfake
        # Map to 0–100 where 50 = perfect symmetry (neutral)
        symmetry_score = float(np.clip((1 - abs(correlation - 0.9)) * 100, 0, 100))

        return {
            "skin_texture"  : round(skin_score, 1),
            "edge_sharpness": round(edge_score, 1),
            "symmetry"      : round(symmetry_score, 1),
        }

    except Exception as exc:
        print(f"[Predict] Analysis score error (non-fatal): {exc}")
        return {"skin_texture": 0.0, "edge_sharpness": 0.0, "symmetry": 0.0}


# ── Main prediction function ──────────────────────────────────
def predict(image_input) -> dict:
    """
    Run full prediction pipeline on a single face image.

    Parameters
    ----------
    image_input : str | PIL.Image | np.ndarray
        The face image to analyse.

    Returns
    -------
    dict with keys:
        label       : str  — "REAL" or "DEEPFAKE"
        confidence  : float — 0–100 %
        probability : float — raw sigmoid output (0–1)
        risk        : str  — "Low" | "Medium" | "High"
        scores      : dict — analysis breakdown scores

    Raises
    ------
    FileNotFoundError  if model is missing.
    ValueError         if preprocessing fails.
    """
    model    = get_model()
    tensor   = preprocess_image(image_input)
    prob_raw = float(model.predict(tensor, verbose=0)[0][0])

    # Class decision (1 = real, 0 = fake in alphabetical label order)
    # Adjust to your dataset's label encoding if different
    is_real    = prob_raw >= THRESHOLD
    label      = "REAL" if is_real else "DEEPFAKE"
    confidence = prob_raw * 100 if is_real else (1 - prob_raw) * 100

    # ── Risk rating ────────────────────────────────────────
    # Based on how far the probability is from the safe zone
    fake_prob = 1 - prob_raw   # probability of being a deepfake
    if   fake_prob < 0.30:
        risk = "Low"
    elif fake_prob < 0.65:
        risk = "Medium"
    else:
        risk = "High"

    scores = compute_analysis_scores(image_input)

    return {
        "label"      : label,
        "confidence" : round(confidence, 2),
        "probability": round(prob_raw, 4),
        "risk"       : risk,
        "scores"     : scores,
    }


# ── CLI quick-test ────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/predict.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    try:
        result = predict(img_path)
        print(f"\n{'─'*40}")
        print(f"  Image     : {img_path}")
        print(f"  Label     : {result['label']}")
        print(f"  Confidence: {result['confidence']:.2f}%")
        print(f"  Risk      : {result['risk']}")
        print(f"  Scores    : {result['scores']}")
        print(f"{'─'*40}\n")
    except FileNotFoundError as exc:
        print(f"[Predict] ERROR — {exc}")
    except Exception as exc:
        print(f"[Predict] Unexpected error — {exc}")
        raise
