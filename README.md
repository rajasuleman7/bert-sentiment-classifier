# DistilBERT Financial Sentiment Classifier

Fine-tunes **DistilBERT** on financial news sentences to classify sentiment as **negative**, **neutral**, or **positive**. Built with Hugging Face Transformers and PyTorch — includes a custom training loop with class-weighted loss, evaluation metrics, and a standalone inference pipeline.

---

## Features

- **DistilBERT base** fine-tuned for 3-class sequence classification
- **financial_phrasebank dataset** — 4840 real financial news sentences (Malo et al., 2014)
- **Class-weighted CrossEntropyLoss** — handles class imbalance correctly
- **Linear warmup + decay** learning rate schedule
- **Gradient clipping** (max norm 1.0) for training stability
- **Evaluation**: accuracy, weighted F1, macro F1, per-class classification report
- **Best model checkpointing** — saves only when validation F1 improves
- **Standalone inference** — predict a single sentence, run interactively, or demo mode
- **8 unit tests** — dataset structure, reproducibility, prediction output validation

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Deep Learning | PyTorch 2.0+ |
| Model | `distilbert-base-uncased` (~66M parameters) |
| Fine-tuning | Hugging Face Transformers 4.40+ |
| Dataset | Hugging Face Datasets (`financial_phrasebank`) |
| Metrics | scikit-learn |
| Testing | pytest |

---

## Model Architecture

```
Input sentence (tokenised, max 128 tokens)
         │
         ▼
DistilBERT encoder (6 layers, 768 hidden dim, ~66M params)
         │
         ▼
[CLS] token representation (768-dim)
         │
         ▼
Dropout (0.2) → Linear(768 → 3)
         │
         ▼
Softmax → {negative, neutral, positive}
```

DistilBERT retains 97% of BERT's accuracy at 40% fewer parameters and 60% faster inference — ideal for domain fine-tuning on limited hardware.

---

## Project Structure

```
bert-sentiment-classifier/
├── src/
│   ├── dataset.py     # Data loading (financial_phrasebank + synthetic fallback)
│   ├── model.py       # DistilBERT model and tokenizer loading
│   ├── train.py       # Full training loop with evaluation and checkpointing
│   └── predict.py     # Inference pipeline (single sentence / interactive / demo)
├── tests/
│   ├── test_dataset.py   # 7 dataset unit tests
│   └── test_predict.py   # 8 inference unit tests
├── data/
│   └── README.md         # Dataset documentation
├── models/               # Saved model weights (generated on training)
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/rajasuleman7/bert-sentiment-classifier.git
cd bert-sentiment-classifier
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Training

```bash
python src/train.py
```

Default: 3 epochs, batch size 16, lr 2e-5, max length 128 tokens.

```bash
# Custom hyperparameters
python src/train.py --epochs 5 --lr 3e-5 --batch_size 32

# Disable class-weighted loss
python src/train.py --no_weights

# Custom output directory
python src/train.py --output_dir models/my-run
```

Training automatically downloads `distilbert-base-uncased` (~260MB) and `financial_phrasebank` on first run. Falls back to synthetic data if the dataset is unavailable.

**Expected results (3 epochs, CPU ~25 min / GPU ~4 min):**

| Metric | Value |
|---|---|
| Val Accuracy | ~82–86% |
| Val F1 (weighted) | ~82–85% |
| Test F1 (macro) | ~80–84% |

---

## Inference

```bash
# Demo mode (predicts 6 example sentences)
python src/predict.py

# Single sentence
python src/predict.py "The company reported record profits this quarter."

# Interactive mode
python src/predict.py --interactive
```

**Example output:**
```
Input: The company reported record profits this quarter.
  [+] POSITIVE  (94.2% confidence)
    negative    0.0231  #####
    neutral     0.0347  ########
    positive    0.9422  #######################
```

---

## Tests

```bash
pytest tests/ -v
```

15 tests — dataset structure, label ranges, reproducibility, prediction output shape, probability constraints, parameter count.

---

## Key Technical Decisions

**Why DistilBERT over BERT?**
DistilBERT gives 97% of BERT's accuracy with 40% fewer parameters and 60% faster inference. For a domain fine-tuning task on short financial sentences (avg ~20 tokens), full BERT provides negligible gains.

**Why class-weighted loss?**
financial_phrasebank is imbalanced (~13% negative, ~58% neutral, ~29% positive). Without weighting, the model learns to predict neutral for everything and still achieves ~58% accuracy. Weighted loss forces it to attend to minority classes.

**Why linear warmup?**
BERT-family models are sensitive to large gradient updates in early training. 10% warmup steps stabilise the first epoch and consistently improve final F1 by 1–3%.

---

## Future Improvements

- Evaluate `finbert` (domain-pre-trained) as a baseline comparison
- Hyperparameter sweep with Optuna or W&B
- Serve as a REST API with FastAPI
- Extend to aspect-level sentiment (per entity in sentence)
