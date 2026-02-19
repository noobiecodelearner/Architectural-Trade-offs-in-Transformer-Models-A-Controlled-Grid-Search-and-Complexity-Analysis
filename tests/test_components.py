"""
Unit Tests for Model, Dataset, and Training Components
"""

import pytest
import torch
from torch.utils.data import DataLoader

from src.model import TransformerClassifier
from src.dataset import simple_tokenizer, build_vocab, IMDbDataset
from src.train import train_model, evaluate_detailed
from src.complexity import compute_theoretical_complexity


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VOCAB_SIZE  = 100
HIDDEN_DIM  = 64
NUM_HEADS   = 2
SEQ_LEN     = 32
BATCH_SIZE  = 4
NUM_CLASSES = 2


@pytest.fixture
def small_model():
    return TransformerClassifier(
        vocab_size=VOCAB_SIZE,
        hidden_dim=HIDDEN_DIM,
        num_heads=NUM_HEADS,
        seq_length=SEQ_LEN,
    )


@pytest.fixture
def tiny_vocab():
    texts = [
        ("this is a great movie", 1),
        ("terrible film waste of time", 0),
        ("amazing wonderful fantastic", 1),
        ("awful boring dull", 0),
    ]
    return build_vocab(texts, min_freq=1)


@pytest.fixture
def tiny_dataset(tiny_vocab):
    texts  = ["this is a great movie", "terrible film"]
    labels = [1, 0]
    return IMDbDataset(texts, labels, tiny_vocab, max_length=SEQ_LEN)


# ---------------------------------------------------------------------------
# Model Tests
# ---------------------------------------------------------------------------

class TestTransformerClassifier:

    def test_output_shape(self, small_model):
        x = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
        out = small_model(x)
        assert out.shape == (BATCH_SIZE, NUM_CLASSES)

    def test_count_parameters(self, small_model):
        n = small_model.count_parameters()
        assert isinstance(n, int)
        assert n > 0

    def test_get_parameter_norms(self, small_model):
        norms = small_model.get_parameter_norms()
        assert "l2_norm"       in norms
        assert "frobenius_norm" in norms
        assert "layer_norms"   in norms
        assert "spectral_norms" in norms
        assert norms["l2_norm"] > 0

    def test_padding_mask(self, small_model):
        """Model should handle sequences with trailing padding (zeros)."""
        x = torch.zeros(BATCH_SIZE, SEQ_LEN, dtype=torch.long)
        x[:, :5] = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, 5))
        out = small_model(x)
        assert out.shape == (BATCH_SIZE, NUM_CLASSES)
        assert not torch.isnan(out).any()

    def test_no_nan_in_forward(self, small_model):
        x = torch.randint(1, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
        out = small_model(x)
        assert not torch.isnan(out).any()


# ---------------------------------------------------------------------------
# Dataset Tests
# ---------------------------------------------------------------------------

class TestDataset:

    def test_tokenizer_lowercases(self):
        tokens = simple_tokenizer("Hello World!")
        assert all(t == t.lower() for t in tokens)

    def test_tokenizer_strips_punctuation(self):
        tokens = simple_tokenizer("Hello, world!")
        assert "," not in tokens
        assert "!" not in tokens

    def test_vocab_has_special_tokens(self, tiny_vocab):
        assert "<pad>" in tiny_vocab
        assert "<unk>" in tiny_vocab
        assert tiny_vocab["<pad>"] == 0
        assert tiny_vocab["<unk>"] == 1

    def test_dataset_length(self, tiny_dataset):
        assert len(tiny_dataset) == 2

    def test_dataset_item_shapes(self, tiny_dataset):
        x, y = tiny_dataset[0]
        assert x.shape == (SEQ_LEN,)
        assert y.shape == ()

    def test_dataset_padding(self, tiny_dataset):
        x, _ = tiny_dataset[1]   # shorter text
        assert x.shape[0] == SEQ_LEN

    def test_dataloader_batch(self, tiny_dataset):
        loader = DataLoader(tiny_dataset, batch_size=2)
        xb, yb = next(iter(loader))
        assert xb.shape == (2, SEQ_LEN)
        assert yb.shape == (2,)


# ---------------------------------------------------------------------------
# Complexity Tests
# ---------------------------------------------------------------------------

class TestComplexity:

    def test_theoretical_complexity_keys(self):
        result = compute_theoretical_complexity(
            input_size=64, hidden_dim=64, num_heads=2, vocab_size=1000
        )
        for key in ["theoretical_params", "theoretical_flops",
                    "estimated_vc_dimension", "estimated_sample_complexity"]:
            assert key in result

    def test_theoretical_complexity_positive(self):
        result = compute_theoretical_complexity(
            input_size=64, hidden_dim=64, num_heads=2, vocab_size=1000
        )
        assert result["theoretical_params"] > 0
        assert result["theoretical_flops"]  > 0

    def test_complexity_scales_with_hidden_dim(self):
        r_small = compute_theoretical_complexity(64, 64, 2, 1000)
        r_large = compute_theoretical_complexity(64, 256, 2, 1000)
        assert r_large["theoretical_params"] > r_small["theoretical_params"]
