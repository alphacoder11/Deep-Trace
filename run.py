# =============================================================
# run.py — DeepTrace End-to-End Runner
# =============================================================
# Convenience script that executes the full pipeline:
#   1. Train the model  (src/train.py)
#   2. Evaluate results (src/evaluate.py)
#
# Usage:
#   python run.py
# =============================================================

import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.train    import train
from src.evaluate import evaluate

if __name__ == "__main__":
    print("\n" + "█" * 55)
    print("  DeepTrace — End-to-End Pipeline")
    print("█" * 55 + "\n")

    try:
        # ── Step 1: Train ──────────────────────────────────
        history = train()

        # ── Step 2: Evaluate ───────────────────────────────
        evaluate(history=history)

        print("\n" + "█" * 55)
        print("  Pipeline Complete ✓")
        print("  Launch UI:  streamlit run app.py")
        print("█" * 55 + "\n")

    except KeyboardInterrupt:
        print("\n[Run] Interrupted by user.")
        sys.exit(0)
    except Exception as exc:
        print(f"\n[Run] Fatal error — {exc}")
        raise
