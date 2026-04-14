import os
import sys
import tensorflow as tf
from tensorflow.keras import layers, regularizers

# Make src/ importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_datasets, build_augmentation_layer

# ── Paths & hyper-parameters ─────────────────────────────────
DATA_DIR       = "data"
MODEL_DIR      = "model"
MODEL_PATH     = os.path.join(MODEL_DIR, "deepfake_model.h5")
IMAGE_SIZE     = (224, 224)
INPUT_SHAPE    = (224, 224, 3)
BATCH_SIZE     = 32

# Phase 1 — frozen base
PHASE1_EPOCHS  = 5
PHASE1_LR      = 1e-4

# Phase 2 — unfreeze last 20 layers
PHASE2_EPOCHS  = 15
PHASE2_LR      = 1e-5          # lower LR prevents catastrophic forgetting
UNFREEZE_LAST  = 20            # number of base layers to unfreeze

TOTAL_EPOCHS   = PHASE1_EPOCHS + PHASE2_EPOCHS   # 20 total


# ── Model builder ─────────────────────────────────────────────
def build_model() -> tf.keras.Model:
    """
    Construct the DeepTrace detection model.

    Architecture
    ------------
    1. Data augmentation layer (training-only)
    2. EfficientNetB0 base (pretrained ImageNet weights, no top)
       — Transfer Learning: reuse low-level edge/texture features
         learned on 1 M images; adapt them to face authenticity.
    3. GlobalAveragePooling2D  → spatial → vector
    4. BatchNormalization      → stabilises activations
    5. Dense(256) + L2 reg     → learns deepfake-specific patterns
    6. Dropout(0.4)            → regularisation, reduces overfitting
    7. Dense(128) + L2 reg     → further abstraction
    8. Dropout(0.3)            → regularisation
    9. Dense(1, sigmoid)       → binary output [0 = fake, 1 = real]

    Returns
    -------
    tf.keras.Model  — compiled Phase-1 model (base frozen)
    """

    # ── Input ────────────────────────────────────────────
    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="image_input")

    # ── Data Augmentation (active only when training=True) ──
    # This keeps augmentation tied to the model graph and
    # ensures it is skipped at inference time automatically.
    augmentation = build_augmentation_layer()
    x = augmentation(inputs, training=True)

    # ── Transfer Learning: EfficientNetB0 base ──────────
    # include_top=False  → remove ImageNet classification head
    # weights='imagenet' → start from learned feature extractor
    # input_tensor       → feed our augmented input directly
    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=INPUT_SHAPE,
    )

    # Phase 1: freeze the entire base so only our custom head trains.
    # This prevents gradient updates from destroying pretrained weights
    # before our head has converged.
    base_model.trainable = False

    x = base_model(x, training=False)  # training=False → BN uses stored stats

    # ── Custom Classification Head ───────────────────────
    # GlobalAveragePooling2D collapses (H, W, C) → (C,)
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    # Batch Normalisation: normalises activations per mini-batch.
    # Speeds up convergence and reduces sensitivity to weight initialisation.
    x = layers.BatchNormalization(name="bn_head")(x)

    # Dense block 1 — L2 regularisation penalises large weights
    x = layers.Dense(
        256,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense_256",
    )(x)

    # Dropout(0.4) — randomly zero 40 % of neurons during training
    # Forces redundant representations → reduces co-adaptation
    x = layers.Dropout(0.4, name="dropout_04")(x)

    # Dense block 2
    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(1e-4),
        name="dense_128",
    )(x)

    # Dropout(0.3) — lighter dropout near the output layer
    x = layers.Dropout(0.3, name="dropout_03")(x)

    # Binary output — sigmoid squashes logit to [0, 1]
    # >0.5 → REAL,  ≤0.5 → FAKE
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs, outputs, name="DeepTrace")

    # ── Compile (Phase 1) ────────────────────────────────
    _compile(model, lr=PHASE1_LR)

    model.summary()
    return model, base_model


def _compile(model: tf.keras.Model, lr: float) -> None:
    """
    Compile model with Adam, binary cross-entropy, and classification metrics.

    Parameters
    ----------
    model : tf.keras.Model
    lr    : float — learning rate
    """
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )


# ── Callbacks ────────────────────────────────────────────────
def build_callbacks(phase: int) -> list:
    """
    Construct training callbacks for a given phase.

    Callbacks used
    --------------
    EarlyStopping        : halts training when val_loss stops improving
                           (patience=5) and restores the best weights.
    ReduceLROnPlateau    : multiplies LR by 0.2 when val_loss plateaus
                           (patience=3) — avoids getting stuck.
    ModelCheckpoint      : saves best model weights by val_accuracy.

    Parameters
    ----------
    phase : int — 1 or 2 (used in checkpoint filename)

    Returns
    -------
    list[tf.keras.callbacks.Callback]
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,  # snap back to best checkpoint on stop
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,        # new_lr = lr × 0.2
        patience=3,
        min_lr=1e-7,
        verbose=1,
    )

    checkpoint_path = os.path.join(MODEL_DIR, f"best_phase{phase}.h5")
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    return [early_stop, reduce_lr, checkpoint]


# ── Custom callback for epoch logging ─────────────────────────────
class EpochLogger(tf.keras.callbacks.Callback):
    """Custom callback to print training progress in a clean format."""
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        print(
            f"  Epoch {epoch + 1:03d} | "
            f"loss={logs.get('loss', 0):.4f}  acc={logs.get('accuracy', 0):.4f}  "
            f"val_loss={logs.get('val_loss', 0):.4f}  val_acc={logs.get('val_accuracy', 0):.4f}  "
            f"lr={float(tf.keras.backend.get_value(self.model.optimizer.lr)):.2e}"
        )


# ── Training orchestration ────────────────────────────────────
def train() -> dict:
    """
    Full two-phase training pipeline.

    Phase 1 — Head-only training
        All EfficientNetB0 layers are frozen.
        Only the custom Dense head learns for 5 epochs.
        Purpose: initialise head weights before touching base.

    Phase 2 — Fine-tuning
        Unfreeze the last 20 layers of EfficientNetB0.
        Retrain with a very small LR (1e-5) for 15 epochs.
        Purpose: adapt high-level feature detectors to faces/deepfakes.

    Returns
    -------
    dict  — merged training history {'loss': [...], 'val_loss': [...], ...}
    """

    # ── Load data ────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  DeepTrace — Training Pipeline")
    print("═" * 55)

    try:
        train_ds, test_ds, class_names = load_datasets(DATA_DIR)
    except FileNotFoundError as exc:
        print(f"[Train] ERROR — {exc}")
        sys.exit(1)

    # ── Build model ──────────────────────────────────────
    model, base_model = build_model()

    # ═══════════════════════════════════════════════════════
    # PHASE 1 — Train only the custom head (base frozen)
    # ═══════════════════════════════════════════════════════
    print(f"\n[Phase 1] Training head — {PHASE1_EPOCHS} epochs, lr={PHASE1_LR}")
    history1 = model.fit(
        train_ds,
        epochs=PHASE1_EPOCHS,
        validation_data=test_ds,
        callbacks=[],  # temporarily disable callbacks
        verbose=1,   # show Keras training progress
    )

    # ═══════════════════════════════════════════════════════
    # PHASE 2 — Fine-tune last 20 layers of EfficientNetB0
    # ═══════════════════════════════════════════════════════
    print(f"\n[Phase 2] Fine-tuning last {UNFREEZE_LAST} layers — {PHASE2_EPOCHS} epochs, lr={PHASE2_LR}")

    # Unfreeze the base model selectively
    base_model.trainable = True
    # Keep all layers before the last UNFREEZE_LAST frozen
    for layer in base_model.layers[:-UNFREEZE_LAST]:
        layer.trainable = False

    # Re-compile with a much smaller LR to avoid destroying pretrained weights
    _compile(model, lr=PHASE2_LR)

    history2 = model.fit(
        train_ds,
        epochs=PHASE2_EPOCHS,
        validation_data=test_ds,
        callbacks=[],  # temporarily disable callbacks
        verbose=1,
    )

    # ── Merge histories ──────────────────────────────────
    merged_history = {}
    for key in history1.history:
        merged_history[key] = history1.history[key] + history2.history.get(key, [])

    # ── Save final model ─────────────────────────────────
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\n[Train] Model saved → {MODEL_PATH}")

    # ── Final evaluation on test set ─────────────────────
    print("\n[Train] Evaluating on test set …")
    results = model.evaluate(test_ds, verbose=1)
    metric_names = model.metrics_names
    for name, val in zip(metric_names, results):
        print(f"  {name:12s}: {val:.4f}")

    return merged_history


# ── Entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    try:
        history = train()
        print("\n[Train] Training complete ✓")
    except Exception as exc:
        print(f"[Train] Fatal error — {exc}")
        raise
