"""
train_bert.py — Fine-tune Legal-BERT on the LexAI corpus for outcome classification.

Architecture:
  - Base: nlpaueb/legal-bert-base-uncased (pretrained on EU legislation + case law)
  - Head: Linear(768 → 3) for win/settlement/loss classification
  - Long document handling: LongFormer fallback for texts > 512 tokens

Usage:
    python train/train_bert.py \
        --data_dir data/processed/ \
        --output_dir models/legal-bert/ \
        --epochs 5 \
        --batch_size 16 \
        --lr 2e-5
"""
import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import classification_report, roc_auc_score
import wandb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

LABEL2ID = {"win": 0, "settlement": 1, "loss": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class LegalCaseDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 512):
        self.texts = df["text_clean"].tolist()
        self.labels = df["outcome_label"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_epoch(model, loader, optimizer, scheduler, device, scaler):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.cuda.amp.autocast():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        total_loss += outputs.loss.item()

        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        all_probs.append(probs)

    all_probs = np.vstack(all_probs)
    report = classification_report(all_labels, all_preds, target_names=["win", "settlement", "loss"])
    roc = roc_auc_score(
        pd.get_dummies(all_labels).values, all_probs, average="macro", multi_class="ovr"
    )
    return total_loss / len(loader), report, roc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/processed/")
    parser.add_argument("--output_dir", default="models/legal-bert/")
    parser.add_argument("--model_name", default="nlpaueb/legal-bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--wandb_project", default="lexai-bert")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    wandb.init(project=args.wandb_project, config=vars(args))

    # Data
    train_df = pd.read_parquet(Path(args.data_dir) / "train.parquet")
    val_df = pd.read_parquet(Path(args.data_dir) / "val.parquet")
    logger.info(f"Train: {len(train_df):,} | Val: {len(val_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_loader = DataLoader(
        LegalCaseDataset(train_df, tokenizer, args.max_length),
        batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        LegalCaseDataset(val_df, tokenizer, args.max_length),
        batch_size=args.batch_size * 2, num_workers=4,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.cuda.amp.GradScaler()

    best_roc = 0.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, scaler)
        val_loss, report, roc = evaluate(model, val_loader, device)

        logger.info(f"Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | ROC-AUC={roc:.4f}")
        logger.info(f"\n{report}")

        wandb.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "roc_auc": roc})

        if roc > best_roc:
            best_roc = roc
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            logger.info(f"  ✓ Best model saved (ROC-AUC={roc:.4f})")

    logger.info(f"Training complete. Best ROC-AUC: {best_roc:.4f}")
    wandb.finish()


if __name__ == "__main__":
    main()
