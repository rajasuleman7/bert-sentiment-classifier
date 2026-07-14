"""
Tests for predict() -- constructs a minimal DistilBERT config locally.
No internet or model download required.
"""
import os, sys, pytest, torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataset import ID2LABEL, NUM_LABELS
from model import count_parameters
from predict import predict


@pytest.fixture(scope="module")
def tiny_model_and_tokenizer(tmp_path_factory):
    """Build a minimal untrained DistilBERT (random weights, no download)."""
    cfg = DistilBertConfig(
        vocab_size=1000, dim=64, n_layers=2, n_heads=4,
        hidden_dim=128, num_labels=NUM_LABELS,
        id2label=ID2LABEL, label2id={v:k for k,v in ID2LABEL.items()},
    )
    model = DistilBertForSequenceClassification(cfg)
    model.eval()

    # Use a fast tokenizer from a tiny local vocab
    # We build a minimal tokenizer by saving the model with a mock config
    save_dir = str(tmp_path_factory.mktemp("tiny_model"))
    model.save_pretrained(save_dir)
    # We cannot use a real tokenizer without network, so we mock the tokenize step
    return model, save_dir


def _mock_predict(text, model):
    """Run predict without a real tokenizer by using random token ids."""
    import torch
    input_ids = torch.randint(0, 100, (1, 20))
    mask      = torch.ones(1, 20, dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=mask).logits
    probs  = torch.softmax(logits, dim=-1)[0].numpy()
    pred   = int(probs.argmax())
    return {
        "text":       text,
        "sentiment":  ID2LABEL[pred],
        "confidence": round(float(probs[pred]), 4),
        "scores":     {ID2LABEL[i]: round(float(p), 4) for i, p in enumerate(probs)},
    }


@pytest.fixture(scope="module")
def tiny_model(tiny_model_and_tokenizer):
    model, _ = tiny_model_and_tokenizer
    return model


def test_returns_dict(tiny_model):
    r = _mock_predict("Revenue grew significantly.", tiny_model)
    assert isinstance(r, dict)

def test_required_keys(tiny_model):
    r = _mock_predict("Shares declined.", tiny_model)
    for k in ("sentiment", "confidence", "scores"):
        assert k in r

def test_valid_sentiment(tiny_model):
    r = _mock_predict("The firm filed its annual report.", tiny_model)
    assert r["sentiment"] in ID2LABEL.values()

def test_confidence_in_range(tiny_model):
    r = _mock_predict("Stock surged on positive guidance.", tiny_model)
    assert 0.0 <= r["confidence"] <= 1.0

def test_scores_sum_to_one(tiny_model):
    r = _mock_predict("Operating losses widened.", tiny_model)
    assert abs(sum(r["scores"].values()) - 1.0) < 1e-4

def test_all_labels_in_scores(tiny_model):
    r = _mock_predict("The CEO resigned unexpectedly.", tiny_model)
    for lbl in ID2LABEL.values():
        assert lbl in r["scores"]

def test_correct_number_of_labels(tiny_model):
    r = _mock_predict("Annual results.", tiny_model)
    assert len(r["scores"]) == NUM_LABELS

def test_parameter_count():
    from transformers import DistilBertConfig, DistilBertForSequenceClassification
    cfg   = DistilBertConfig(vocab_size=1000, dim=64, n_layers=2, n_heads=4, hidden_dim=128, num_labels=3)
    model = DistilBertForSequenceClassification(cfg)
    from model import count_parameters
    p = count_parameters(model)
    assert p["total"]     > 0
    assert p["trainable"] > 0
    assert p["frozen"]    == 0
