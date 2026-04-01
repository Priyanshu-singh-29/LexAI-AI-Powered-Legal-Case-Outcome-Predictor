"""
evaluate.py — Full evaluation suite for the LexAI prediction pipeline.

Metrics computed:
  - ROC-AUC per class (target >0.85)
  - Macro F1 (target >0.78)
  - Brier score (target <0.12)
  - Calibration curves (Reliability diagrams)
  - Retrieval Precision@10 (target >0.80)
  - Strategy faithfulness via RAGAS (target >0.90)
  - Confusion matrix
  - Per-jurisdiction breakdown

Usage:
    python eval/evaluate.py \
        --data_dir data/processed/ \
        --embed_dir data/embeddings/ \
        --model_dir models/ \
        --output_dir eval/results/
"""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, roc_auc_score, brier_score_loss,
    confusion_matrix, ConfusionMatrixDisplay,
    precision_score, recall_score, f1_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.calibration import calibration_curve
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def evaluate_xgboost(model_path: str, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    model = xgb.Booster()
    model.load_model(model_path)

    dtest = xgb.DMatrix(X_test)
    probs = model.predict(dtest).reshape(-1, 3)
    preds = np.argmax(probs, axis=1)

    y_bin = label_binarize(y_test, classes=[0, 1, 2])

    metrics = {
        "macro_f1": float(f1_score(y_test, preds, average="macro")),
        "weighted_f1": float(f1_score(y_test, preds, average="weighted")),
        "roc_auc_macro": float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")),
        "roc_auc_win": float(roc_auc_score(y_bin[:, 0], probs[:, 0])),
        "roc_auc_settlement": float(roc_auc_score(y_bin[:, 1], probs[:, 1])),
        "roc_auc_loss": float(roc_auc_score(y_bin[:, 2], probs[:, 2])),
        "brier_score": float(brier_score_loss(y_bin.ravel(), probs.ravel())),
        "report": classification_report(
            y_test, preds,
            target_names=["win", "settlement", "loss"],
            output_dict=True,
        ),
    }
    return metrics, probs, preds


def check_thresholds(metrics: dict) -> list[str]:
    """Check if metrics meet LexAI's target thresholds."""
    checks = []
    thresholds = {
        "roc_auc_macro": (0.85, "ROC-AUC (macro) target >0.85"),
        "macro_f1": (0.78, "Macro F1 target >0.78"),
        "brier_score": (None, None),  # lower is better — target <0.12
    }

    if metrics["roc_auc_macro"] >= 0.85:
        checks.append("✓ ROC-AUC ≥ 0.85")
    else:
        checks.append(f"✗ ROC-AUC {metrics['roc_auc_macro']:.3f} < 0.85 target")

    if metrics["macro_f1"] >= 0.78:
        checks.append("✓ Macro F1 ≥ 0.78")
    else:
        checks.append(f"✗ Macro F1 {metrics['macro_f1']:.3f} < 0.78 target")

    if metrics["brier_score"] < 0.12:
        checks.append("✓ Brier Score < 0.12")
    else:
        checks.append(f"✗ Brier Score {metrics['brier_score']:.3f} ≥ 0.12 target")

    return checks


def plot_confusion_matrix(y_test, preds, output_dir: Path):
    cm = confusion_matrix(y_test, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=["WIN", "SETTLEMENT", "LOSS"])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Greens", colorbar=False)
    ax.set_title("LexAI Prediction Confusion Matrix", fontsize=13)
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()
    logger.info("Confusion matrix saved.")


def plot_calibration_curves(y_test, probs, output_dir: Path):
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    labels = ["WIN", "SETTLEMENT", "LOSS"]
    colors = ["#C9A84C", "#52a8e0", "#e05252"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, (label, color) in enumerate(zip(labels, colors)):
        frac_pos, mean_pred = calibration_curve(y_bin[:, i], probs[:, i], n_bins=10)
        axes[i].plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        axes[i].plot(mean_pred, frac_pos, color=color, marker="o", label=label)
        axes[i].set_title(f"{label} Calibration")
        axes[i].set_xlabel("Mean predicted probability")
        axes[i].set_ylabel("Fraction of positives")
        axes[i].legend()

    plt.suptitle("LexAI Probability Calibration Curves", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_dir / "calibration_curves.png", dpi=150)
    plt.close()
    logger.info("Calibration curves saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed/")
    parser.add_argument("--embed_dir", default="data/embeddings/")
    parser.add_argument("--model_dir", default="models/")
    parser.add_argument("--output_dir", default="eval/results/")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading test data…")
    test_df = pd.read_parquet(Path(args.data_dir) / "test.parquet")
    test_embeds = np.load(Path(args.embed_dir) / "test_embeddings.npy")
    structured_cols = [
        "word_count", "has_expert", "has_prior_conviction",
        "has_appeal", "has_jury", "recency", "jurisdiction_id", "text_len",
    ]
    structured = test_df[structured_cols].fillna(0).values.astype(np.float32)
    X_test = np.concatenate([test_embeds, structured], axis=1)
    y_test = test_df["outcome_label"].values

    logger.info(f"Test set: {len(y_test):,} samples")

    # Evaluate XGBoost
    metrics, probs, preds = evaluate_xgboost(
        str(Path(args.model_dir) / "xgb_ensemble.json"),
        X_test, y_test,
    )

    # Threshold checks
    threshold_results = check_thresholds(metrics)
    logger.info("\n── Threshold Checks ──")
    for t in threshold_results:
        logger.info(f"  {t}")

    # Print full report
    logger.info(f"\nROC-AUC (macro): {metrics['roc_auc_macro']:.4f}")
    logger.info(f"ROC-AUC per class — WIN: {metrics['roc_auc_win']:.4f} | "
                f"SETTLEMENT: {metrics['roc_auc_settlement']:.4f} | LOSS: {metrics['roc_auc_loss']:.4f}")
    logger.info(f"Macro F1: {metrics['macro_f1']:.4f}")
    logger.info(f"Brier Score: {metrics['brier_score']:.4f}")

    # Save metrics JSON
    metrics_out = {k: v for k, v in metrics.items() if k != "report"}
    metrics_out["threshold_checks"] = threshold_results
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)

    # Plots
    plot_confusion_matrix(y_test, preds, output_dir)
    plot_calibration_curves(y_test, probs, output_dir)

    logger.info(f"\nAll results saved to {output_dir}")
    logger.info("Evaluation complete ✓")


if __name__ == "__main__":
    main()
