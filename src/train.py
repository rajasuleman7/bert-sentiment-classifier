
"""
Fine-tune DistilBERT on financial news sentiment data.

Usage:
    python src/train.py
    python src/train.py --epochs 5 --lr 3e-5 --batch_size 32
"""

import os, sys, argparse, json
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.path.insert(0, os.path.dirname(__file__))
from dataset import load_financial_dataset, tokenize_dataset, get_class_weights, ID2LABEL
from model import load_model_and_tokenizer, count_parameters


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune DistilBERT for financial sentiment")
    p.add_argument("--epochs",     type=int,   default=3)
    p.add_argument("--batch_size", type=int,   default=16)
    p.add_argument("--lr",         type=float, default=2e-5)
    p.add_argument("--max_length", type=int,   default=128)
    p.add_argument("--warmup",     type=float, default=0.1)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--output_dir", type=str,   default="models/distilbert-financial")
    p.add_argument("--no_weights", action="store_true", help="Disable class-weighted loss")
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def compute_metrics(preds, labels):
    return {
        "accuracy":    round(accuracy_score(labels, preds), 4),
        "f1_weighted": round(f1_score(labels, preds, average="weighted", zero_division=0), 4),
        "f1_macro":    round(f1_score(labels, preds, average="macro",    zero_division=0), 4),
    }


def evaluate(model, loader, device, loss_fn):
    model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0
    with torch.no_grad():
        for batch in loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            lbls  = batch["labels"].to(device)
            out   = model(input_ids=ids, attention_mask=mask)
            total_loss += loss_fn(out.logits, lbls).item()
            all_preds.extend(out.logits.argmax(-1).cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())
    m = compute_metrics(all_preds, all_labels)
    m["loss"] = round(total_loss / len(loader), 4)
    return m, all_preds, all_labels


def train():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    print("=" * 60)
    print("  DISTILBERT FINANCIAL SENTIMENT -- TRAINING")
    print("=" * 60)
    print(f"  Device : {device}  |  Epochs: {args.epochs}  |  LR: {args.lr}")

    raw_ds = load_financial_dataset(seed=args.seed)
    model, tokenizer = load_model_and_tokenizer()
    tok_ds = tokenize_dataset(raw_ds, tokenizer, max_length=args.max_length)

    params = count_parameters(model)
    print(f"  Parameters: {params['total']:,} total | {params['trainable']:,} trainable")

    train_loader = DataLoader(tok_ds["train"],      batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(tok_ds["validation"], batch_size=args.batch_size)
    test_loader  = DataLoader(tok_ds["test"],       batch_size=args.batch_size)

    if args.no_weights:
        loss_fn = CrossEntropyLoss()
    else:
        weights  = get_class_weights(raw_ds["train"])
        loss_fn  = CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float).to(device))
        print(f"  Class weights: {[round(w,3) for w in weights]}")

    model.to(device)
    optimizer    = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps  = len(train_loader) * args.epochs
    scheduler    = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * args.warmup),
        num_training_steps=total_steps)

    best_f1, best_epoch, history = 0.0, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, steps = 0.0, 0
        print(f"\nEpoch {epoch}/{args.epochs}")
        for batch in train_loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            lbls = batch["labels"].to(device)
            optimizer.zero_grad()
            out  = model(input_ids=ids, attention_mask=mask)
            loss = loss_fn(out.logits, lbls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
            steps      += 1
            if steps % 20 == 0:
                print(f"  step {steps}/{len(train_loader)}  loss={train_loss/steps:.4f}")

        val_m, _, _ = evaluate(model, val_loader, device, loss_fn)
        print(f"  Val -- acc={val_m['accuracy']:.4f}  f1={val_m['f1_weighted']:.4f}  loss={val_m['loss']:.4f}")
        history.append({"epoch": epoch, "train_loss": round(train_loss/steps, 4), **val_m})

        if val_m["f1_weighted"] > best_f1:
            best_f1, best_epoch = val_m["f1_weighted"], epoch
            os.makedirs(args.output_dir, exist_ok=True)
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
            print(f"  Saved best model (f1={best_f1:.4f})")

    print(f"\nBest model: epoch {best_epoch}  val_f1={best_f1:.4f}")
    test_m, test_preds, test_labels = evaluate(model, test_loader, device, loss_fn)
    print(f"Test  -- acc={test_m['accuracy']:.4f}  f1={test_m['f1_weighted']:.4f}")
    print("\nClassification Report:")
    print(classification_report(test_labels, test_preds, target_names=list(ID2LABEL.values())))

    log = {"args": vars(args), "best_epoch": best_epoch,
           "best_val_f1": best_f1, "test": test_m, "history": history}
    with open(os.path.join(args.output_dir, "training_log.json"), "w") as fh:
        json.dump(log, fh, indent=2)
    print("Training complete.")


if __name__ == "__main__":
    train()
