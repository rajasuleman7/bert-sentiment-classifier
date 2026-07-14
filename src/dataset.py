"""
Dataset preparation -- financial news sentiment (3-class).
Uses financial_phrasebank via Hugging Face; falls back to synthetic data.
Labels: 0=negative, 1=neutral, 2=positive
"""

import random
import numpy as np
from datasets import load_dataset, Dataset, DatasetDict
from transformers import PreTrainedTokenizer

LABEL2ID   = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL   = {0: "negative", 1: "neutral", 2: "positive"}
NUM_LABELS = 3


def load_financial_dataset(test_size=0.15, val_size=0.10, seed=42):
    """Load financial_phrasebank or fall back to synthetic dataset."""
    try:
        ds    = load_dataset("financial_phrasebank", "sentences_allagree",
                             trust_remote_code=True)
        split = ds["train"].train_test_split(test_size=test_size + val_size, seed=seed)
        vt    = split["test"].train_test_split(
                    test_size=test_size / (test_size + val_size), seed=seed)
        return DatasetDict({"train": split["train"],
                            "validation": vt["train"], "test": vt["test"]})
    except Exception as e:
        print(f"HF dataset unavailable ({e}) -- using synthetic data.")
        return _synthetic_dataset(seed=seed)


def _synthetic_dataset(n=2000, seed=42):
    random.seed(seed)
    templates = {
        0: ["The company reported a significant decline in quarterly revenue.",
            "Shares fell sharply after the profit warning was issued.",
            "The firm announced layoffs affecting thousands of employees.",
            "Operating losses widened in the latest financial period.",
            "Credit rating was downgraded citing increased debt burden.",
            "The stock tumbled following disappointing earnings results.",
            "Sales missed analyst expectations by a wide margin.",
            "Rising costs continue to pressure the company margins."],
        1: ["The board of directors will meet next Tuesday to discuss strategy.",
            "The company filed its annual report with the regulator.",
            "Management announced changes to the executive team structure.",
            "The firm operates in more than 30 countries worldwide.",
            "Quarterly results will be released at the end of the month.",
            "The acquisition is subject to regulatory approval.",
            "The company has approximately 5000 employees globally.",
            "The CEO commented on market conditions during the call."],
        2: ["The company reported record-breaking revenue for the quarter.",
            "Strong demand drove earnings well above analyst forecasts.",
            "The firm secured a major contract worth several billion dollars.",
            "Profit margins expanded significantly year over year.",
            "The stock surged after the company raised its annual guidance.",
            "Customer growth accelerated reflecting strong market momentum.",
            "Operating income grew by 40 percent compared to the prior year.",
            "The company returned significant capital to shareholders."],
    }
    sentences, labels = [], []
    for lbl, tmpl in templates.items():
        for i in range(n // NUM_LABELS):
            noise = random.choice(["", " Analysts are watching closely.",
                                   " This trend is expected to continue."])
            sentences.append(tmpl[i % len(tmpl)] + noise)
            labels.append(lbl)
    idx = list(range(len(sentences)))
    random.shuffle(idx)
    sentences = [sentences[i] for i in idx]
    labels    = [labels[i]    for i in idx]
    full   = Dataset.from_dict({"sentence": sentences, "label": labels})
    split1 = full.train_test_split(test_size=0.25, seed=seed)
    split2 = split1["test"].train_test_split(test_size=0.5, seed=seed)
    return DatasetDict({"train": split1["train"],
                        "validation": split2["train"], "test": split2["test"]})


def tokenize_dataset(dataset, tokenizer, max_length=128):
    """Tokenize all splits with padding and truncation."""
    text_col = "sentence" if "sentence" in dataset["train"].column_names else "text"
    def fn(batch):
        return tokenizer(batch[text_col], padding="max_length",
                         truncation=True, max_length=max_length)
    tok = dataset.map(fn, batched=True, remove_columns=[text_col])
    tok = tok.rename_column("label", "labels")
    tok.set_format("torch")
    return tok


def get_class_weights(dataset):
    """Inverse-frequency class weights for imbalanced data."""
    col    = "label" if "label" in dataset.column_names else "labels"
    counts = np.bincount(list(dataset[col]), minlength=NUM_LABELS).astype(float)
    w      = 1.0 / (counts / counts.sum())
    return (w / w.sum() * NUM_LABELS).tolist()
