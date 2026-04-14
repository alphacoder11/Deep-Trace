# =============================================================
# src/evaluate.py — DeepTrace Model Evaluation
# =============================================================
# Generates and saves all evaluation artefacts:
#   • Confusion Matrix heatmap
#   • ROC Curve with AUC score
#   • Training History graphs
#   • Full Classification Report (printed to terminal)
# =============================================================

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")           # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
)

# Make src/ importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_datasets

# ── Paths ─────────────────────────────────────────────────────
DATA_DIR   = "data"
MODEL_DIR  = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "deepfake_model.h5")

CONFUSION_MATRIX_PATH  = os.path.join(MODEL_DIR, "confusion_matrix.png")
ROC_CURVE_PATH         = os.path.join(MODEL_DIR, "roc_curve.png")
TRAINING_HISTORY_PATH  = os.path.join(MODEL_DIR, "training_history.png")
CLASS_DISTRIBUTION_PATH = os.path.join(MODEL_DIR, "class_distribution.png")

# ── Plot style ────────────────────────────────────────────────
plt.style.use("dark_background")
ACCENT = "#00d4ff"      # cyan accent for DeepTrace brand colour


# ── Helpers ───────────────────────────────────────────────────
def _ensure_model_dir() -> None:
    """Create model/ directory if absent."""
    os.makedirs(MODEL_DIR, exist_ok=True)


def load_model_safe(path: str) -> tf.keras.Model:
    """
    Load a saved Keras model with error handling.

    Parameters
    ----------
    path : str — file path to the .h5 model

    Returns
    -------
    tf.keras.Model

    Raises
    ------
    FileNotFoundError  if the model file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. "
            "Run src/train.py first."
        )
    print(f"[Evaluate] Loading model from {path} …")
    return tf.keras.models.load_model(path)


def get_predictions(model: tf.keras.Model, dataset) -> tuple:
    """
    Run inference on the full dataset and collect labels + scores.

    Parameters
    ----------
    model   : tf.keras.Model
    dataset : tf.data.Dataset  (batched, normalised)

    Returns
    -------
    tuple(np.ndarray, np.ndarray, np.ndarray)
        y_true     : ground-truth binary labels  (N,)
        y_pred_raw : sigmoid probabilities        (N,)
        y_pred     : thresholded predictions      (N,)  threshold = 0.5
    """
    y_true_list, y_raw_list = [], []

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_raw_list.append(preds.flatten())
        y_true_list.append(labels.numpy().flatten())

    y_true     = np.concatenate(y_true_list).astype(int)
    y_pred_raw = np.concatenate(y_raw_list)
    y_pred     = (y_pred_raw >= 0.5).astype(int)

    return y_true, y_pred_raw, y_pred


# ── Confusion Matrix ─────────────────────────────────────────
def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                           class_names: list) -> None:
    """
    Generate and save a styled confusion matrix heatmap.

    The confusion matrix shows:
        • True Positives  (REAL predicted as REAL)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(3, 2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        square=True,
        cbar_kws={'shrink': 0.8},
        annot_kws={'size': 14, 'weight': 'bold'}
    )
    ax.set_title("Confusion Matrix", fontsize=8, fontweight='bold', pad=10)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)
    
    # Add TP, TN, FP, FN annotations
    if len(class_names) == 2:
        ax.text(0.5, -0.25, f'TN: {cm[0,0]}', ha='center', transform=ax.transAxes, fontsize=6)
        ax.text(0.5, -0.35, f'FP: {cm[0,1]}', ha='center', transform=ax.transAxes, fontsize=6)
        ax.text(1.5, -0.25, f'FN: {cm[1,0]}', ha='center', transform=ax.transAxes, fontsize=6)
        ax.text(1.5, -0.35, f'TP: {cm[1,1]}', ha='center', transform=ax.transAxes, fontsize=6)

    _ensure_model_dir()
    fig.savefig(CONFUSION_MATRIX_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Confusion matrix saved → {CONFUSION_MATRIX_PATH}")


# ── ROC Curve ─────────────────────────────────────────────────
def plot_roc_curve(y_true: np.ndarray, y_pred_raw: np.ndarray) -> None:
    """
    Plot ROC curve with AUC score.

    Parameters
    ----------
    y_true     : ground‑truth binary labels
    y_pred_raw : raw model probabilities (sigmoid output)

    Saves the plot to ``model/roc_curve.png``.
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_raw)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(3, 2))
    ax.plot(fpr, tpr, color=ACCENT, lw=3, label=f"ROC Curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=2, label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.3, color=ACCENT)
    
    # Add key points annotation
    ax.scatter([0], [0], color='red', s=100, zorder=5, label='Origin (0,0)')
    ax.scatter([1], [1], color='green', s=100, zorder=5, label='Perfect (1,1)')
    
    ax.set_title("ROC Curve", fontsize=8, fontweight='bold', pad=10)
    ax.set_xlabel("FPR", fontsize=8)
    ax.set_ylabel("TPR", fontsize=8)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])

    _ensure_model_dir()
    fig.savefig(ROC_CURVE_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] ROC curve saved → {ROC_CURVE_PATH}  (AUC={roc_auc:.4f})")


# ── Training History ─────────────────────────────────────────
def plot_training_history(history: dict) -> None:
    """
    Plot and save training + validation loss and accuracy curves.

    These curves diagnose overfitting (train ≫ val) or under-fitting
    (both curves high) so we can tune the model accordingly.

    Parameters
    ----------
    history : dict  — keys: 'loss', 'val_loss', 'accuracy', 'val_accuracy'
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4, 2))
    fig.suptitle("Training History", fontsize=8, color=ACCENT)

    epochs = range(1, len(history["loss"]) + 1)

    # ── Loss subplot ──────────────────────────────────
    ax = ax1
    ax.plot(epochs, history["loss"],     color=ACCENT,  lw=2, label="Train Loss")
    ax.plot(epochs, history["val_loss"], color="#ff6b6b", lw=2, label="Val Loss",   linestyle="--")
    ax.set_title("Loss",     color="white")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.2)

    # ── Accuracy subplot ──────────────────────────────
    ax = axes[1]
    ax.plot(epochs, history["accuracy"],     color=ACCENT,   lw=2, label="Train Acc")
    ax.plot(epochs, history["val_accuracy"], color="#ff6b6b", lw=2, label="Val Acc",    linestyle="--")
    ax.set_title("Accuracy", color="white")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()
    _ensure_model_dir()
    fig.savefig(TRAINING_HISTORY_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Evaluate] Training history saved → {TRAINING_HISTORY_PATH}")


# ── Class Distribution ──────────────────────────────────────
def plot_class_distribution(
    test_ds: tf.data.Dataset, class_names: list[str], save_path: str = CLASS_DISTRIBUTION_PATH
) -> None:
    """
    Create and save class distribution plot.
    
    Parameters
    ----------
    test_ds : tf.data.Dataset
        Test dataset containing images and labels
    class_names : list[str]
        List of class names
    save_path : str
        Path to save the plot
    """
    plt.figure(figsize=(3, 2))
    
    # Count samples in each class
    class_counts = {name: 0 for name in class_names}
    
    for _, labels in test_ds:
        for label in labels:
            class_idx = int(label.numpy())
            if class_idx < len(class_names):
                class_counts[class_names[class_idx]] += 1
    
    # Create bar plot with attractive colors
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']  # Red, Green, Blue, Orange
    bars = plt.bar(class_counts.keys(), class_counts.values(), 
                  color=colors[:len(class_names)], alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for bar, count in zip(bars, class_counts.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(class_counts.values())*0.01,
                str(count), ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.title('Class Distribution', fontsize=8, fontweight='bold', pad=10)
    plt.xlabel('Class', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Evaluate] Class distribution saved to {save_path}")


# ── Classification Report ─────────────────────────────────────
def print_classification_report(y_true: np.ndarray, y_pred: np.ndarray,
                                  class_names: list[str]) -> None:
    """
    Print a full sklearn classification report to stdout.

    Includes per-class Precision, Recall, F1-Score, and Support,
    plus macro/weighted averages.

    Parameters
    ----------
    y_true       : ground-truth labels
    y_pred       : thresholded predicted labels
    class_names  : list of class label strings
    """
    print("\n" + "═" * 55)
    print("  Classification Report")
    print("═" * 55)
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)


# ── Main evaluation entry point ───────────────────────────────
def evaluate(history: dict | None = None) -> None:
    """
    Full evaluation pipeline.

    Loads the saved model, runs inference on test data,
    generates all plots, and prints the classification report.

    Parameters
    ----------
    history : dict | None
        Training history dict from model.fit().
        If None, a placeholder flat history is used so plots
        can still be generated (useful for testing).
    """
    try:
        # Load model
        model = load_model_safe(MODEL_PATH)

        # Load test dataset
        _, test_ds, class_names = load_datasets(DATA_DIR)

        # Collect predictions
        print("[Evaluate] Running inference on test set …")
        y_true, y_pred_raw, y_pred = get_predictions(model, test_ds)

        # Scalar metrics
        loss, accuracy = model.evaluate(test_ds, verbose=0)[:2]
        print(f"\n[Evaluate] Test Accuracy : {accuracy:.4f}")
        print(f"[Evaluate] Test Loss     : {loss:.4f}")

        # Plots
        plot_confusion_matrix(y_true, y_pred, class_names)
        plot_roc_curve(y_true, y_pred_raw)
        plot_class_distribution(test_ds, class_names)

        if history:
            plot_training_history(history)
        else:
            print("[Evaluate] No history provided — skipping training history plot.")

        # Classification report
        print_classification_report(y_true, y_pred, class_names)

        print("\n[Evaluate] All evaluation artefacts saved ✓")

    except FileNotFoundError as exc:
        print(f"[Evaluate] ERROR — {exc}")
    except Exception as exc:
        print(f"[Evaluate] Unexpected error — {exc}")
        raise


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    evaluate()
