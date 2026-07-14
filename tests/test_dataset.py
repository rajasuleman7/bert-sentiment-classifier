
"""Unit tests for dataset module -- no GPU required."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from dataset import _synthetic_dataset, get_class_weights, NUM_LABELS


def test_splits_exist():
    ds = _synthetic_dataset(n=300, seed=0)
    assert set(ds.keys()) == {"train", "validation", "test"}

def test_required_columns():
    ds = _synthetic_dataset(n=300, seed=0)
    for split in ds.values():
        assert "sentence" in split.column_names
        assert "label"    in split.column_names

def test_labels_in_range():
    ds = _synthetic_dataset(n=300, seed=0)
    for split in ds.values():
        for lbl in split["label"]:
            assert 0 <= lbl < NUM_LABELS

def test_no_empty_sentences():
    ds = _synthetic_dataset(n=300, seed=0)
    for split in ds.values():
        for s in split["sentence"]:
            assert len(s.strip()) > 0

def test_class_weights_length():
    ds = _synthetic_dataset(n=300, seed=0)
    assert len(get_class_weights(ds["train"])) == NUM_LABELS

def test_class_weights_positive():
    ds = _synthetic_dataset(n=300, seed=0)
    for w in get_class_weights(ds["train"]):
        assert w > 0

def test_reproducibility():
    ds1 = _synthetic_dataset(n=200, seed=42)
    ds2 = _synthetic_dataset(n=200, seed=42)
    assert ds1["train"]["sentence"] == ds2["train"]["sentence"]
