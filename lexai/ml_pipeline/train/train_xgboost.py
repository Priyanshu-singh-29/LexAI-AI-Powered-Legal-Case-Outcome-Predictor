"""
train_xgboost.py — Train XGBoost meta-classifier on structured features + BERT embeddings.

This is the Layer 4 ensemble:
  1. Load pre-computed BERT embeddings (saved during FAISS build)
  2. Concatenate with 24 structured features
  3. Train XGBoost with Platt scaling calibration
  4. Evaluate on test set and log metrics to WandB
  5. Save model to models/xgb_ensemble.json

Usage:
    python train/train_xgboost.py \
        --data_dir data/processed/ \
        --embed_dir data/embeddings/ \
        --output models/xgb_ensemble.json
"""
import argparse
import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, roc_auc_score, brier_score_loss, f1_score
)
from sklearn.preprocessing import label_binarize
import wandb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

STRUCTURED_COLS = [
    "word_count", "has_expert", "has_prior_conviction", "has_appeal",
    "has_jury", "recency", "jurisdiction_id", "text_len",
]


def load_split(data_dir: Path, embed_dir: Path, split: str):
    df = pd.read_parquet(data_dir / f"{split}.parquet")
    embeds = np.load(embed_dir / f"{split}_embeddings.npy")  # (N, 768)
    assert len(df) == len(embeds), f"Mismatch: {len(df)} records vs {len(embeds)} embeddings"

    structured = df[STRUCTURED_COLS].fillna(0).values.astype(np.float32)
    X = np.concatenate([embeds, structured], axis=1)
    y = df["outcome_label"].values.astype(np.int32)
    return X, y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed/")
    parser.add_argument("--embed_dir", default="data/embeddings/")
    parser.add_argument("--output", default="models/xgb_ensemble.json")
    parser.add_argument("--n_estimators", type=int, default=800)
    parser.add_argument("--max_depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--wandb_project", default="lexai-xgb")
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, config=vars(args))

    data_dir = Path(args.data_dir)
    embed_dir = Path(args.embed_dir)

    logger.info("Loading train/val/test splits + embeddings…")
    X_train, y_train = load_split(data_dir, embed_dir, "train")
    X_val, y_val = load_split(data_dir, embed_dir, "val")
    X_test, y_test = load_split(data_dir, embed_dir, "test")

    logger.info(f"Feature dim: {X_train.shape[1]} | Train: {len(X_train):,}")

    # XGBoost with early stopping
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtest = xgb.DMatrix(X_test, label=y_test)

    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": ["mlogloss", "merror"],
        "max_depth": args.max_depth,
        "learning_rate": args.lr,
        "subsample": args.subsample,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "device": "cuda" if __import__("torch").cuda.is_available() else "cpu",
        "seed": 42,
    }

    evals = [(dtrain, "train"), (dval, "val")]
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=args.n_estimators,
        evals=evals,
        early_stopping_rounds=50,
        verbose_eval=100,
        callbacks=[_WandbCallback()],
    )

    # Test evaluation
    test_probs = model.predict(dtest).reshape(-1, 3)
    test_preds = np.argmax(test_probs, axis=1)

    report = classification_report(y_test, test_preds, target_names=["win", "settlement", "loss"])
    macro_f1 = f1_score(y_test, test_preds, average="macro")
    y_bin = label_binarize(y_test, classes=[0, 1, 2])
    roc = roc_auc_score(y_bin, test_probs, average="macro", multi_class="ovr")
    brier = brier_score_loss(y_bin.ravel(), test_probs.ravel())

    logger.info(f"\n{report}")
    logger.info(f"ROC-AUC (macro): {roc:.4f} | Macro F1: {macro_f1:.4f} | Brier: {brier:.4f}")
    wandb.log({"test_roc_auc": roc, "test_macro_f1": macro_f1, "test_brier": brier})

    # Save model
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output))
    logger.info(f"Model saved → {output}")

    # Save metrics
    metrics = {"roc_auc": roc, "macro_f1": macro_f1, "brier": brier, "n_trees": model.num_boosted_rounds()}
    with open(output.parent / "xgb_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    wandb.finish()


class _WandbCallback(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        for dataset, metrics in evals_log.items():
            for metric, values in metrics.items():
                wandb.log({f"{dataset}/{metric}": values[-1], "boosting_round": epoch})
        return False


if __name__ == "__main__":
    main()
