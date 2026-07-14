
"""
Inference -- load fine-tuned DistilBERT and classify financial sentences.

Usage:
    python src/predict.py                              # demo mode
    python src/predict.py "Shares fell after results"
    python src/predict.py --interactive
"""

import os, sys, argparse
import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

sys.path.insert(0, os.path.dirname(__file__))
from dataset import ID2LABEL

DEFAULT_MODEL = "models/distilbert-financial"
DEMO_SENTENCES = [
    "The company reported record-breaking revenue for the quarter.",
    "Shares fell sharply after the profit warning was issued.",
    "The board of directors will meet next Tuesday to discuss strategy.",
    "The firm secured a major contract worth several billion dollars.",
    "Operating losses widened due to rising material costs.",
    "Management announced changes to the executive team structure.",
]


def load(model_dir=DEFAULT_MODEL):
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"No model at '{model_dir}'. Run 'python src/train.py' first.")
    tok   = DistilBertTokenizerFast.from_pretrained(model_dir)
    model = DistilBertForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return model, tok


def predict(text, model, tokenizer, device="cpu"):
    enc   = tokenizer(text, return_tensors="pt", truncation=True,
                      padding=True, max_length=128).to(device)
    with torch.no_grad():
        logits = model(**enc).logits
    probs  = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred   = int(probs.argmax())
    return {
        "text":       text,
        "sentiment":  ID2LABEL[pred],
        "confidence": round(float(probs[pred]), 4),
        "scores":     {ID2LABEL[i]: round(float(p), 4) for i, p in enumerate(probs)},
    }


def display(result):
    icons = {"positive": "[+]", "neutral": "[=]", "negative": "[-]"}
    print(f"  {icons[result['sentiment']]} {result['sentiment'].upper()}  "
          f"({result['confidence']*100:.1f}% confidence)")
    for lbl, score in result["scores"].items():
        bar = "#" * int(score * 25)
        print(f"    {lbl:10s} {score:.4f}  {bar}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text",          nargs="?", default=None)
    p.add_argument("--model_dir",   default=DEFAULT_MODEL)
    p.add_argument("--interactive", action="store_true")
    args   = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load(args.model_dir)
    model.to(device)

    if args.interactive:
        print("Interactive mode. Enter a sentence (Ctrl-C to quit):")
        while True:
            try:
                t = input("> ").strip()
                if t: display(predict(t, model, tokenizer, device))
            except KeyboardInterrupt:
                break
    elif args.text:
        display(predict(args.text, model, tokenizer, device))
    else:
        print("\n=== DEMO PREDICTIONS ===\n")
        for sent in DEMO_SENTENCES:
            print(f"Input: {sent}")
            display(predict(sent, model, tokenizer, device))
            print()


if __name__ == "__main__":
    main()
