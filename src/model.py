
"""DistilBERT model for 3-class sequence classification."""
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
from dataset import LABEL2ID, ID2LABEL, NUM_LABELS

MODEL_CHECKPOINT = "distilbert-base-uncased"

def load_model_and_tokenizer(checkpoint=MODEL_CHECKPOINT):
    tokenizer = DistilBertTokenizerFast.from_pretrained(checkpoint)
    model = DistilBertForSequenceClassification.from_pretrained(
        checkpoint, num_labels=NUM_LABELS, id2label=ID2LABEL, label2id=LABEL2ID)
    return model, tokenizer

def count_parameters(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}
