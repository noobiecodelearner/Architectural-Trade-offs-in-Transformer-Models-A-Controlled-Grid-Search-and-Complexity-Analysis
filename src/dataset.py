"""
IMDb Dataset Loading, Vocabulary Building, and PyTorch Dataset Wrapper
"""

import os
import re
import pickle
import tarfile
from collections import Counter
from typing import List, Tuple, Dict, Optional

import torch
from torch.utils.data import Dataset
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Tokenization & Vocabulary
# ---------------------------------------------------------------------------

def simple_tokenizer(text: str) -> List[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return text.split()


def build_vocab(train_data: List[Tuple[str, int]], min_freq: int = 5) -> Dict[str, int]:
    """
    Build a word-index vocabulary from training data.

    Args:
        train_data: List of (text, label) pairs.
        min_freq: Minimum token frequency to include in vocab.

    Returns:
        Dictionary mapping token -> integer index.
        Index 0 is reserved for <pad>, index 1 for <unk>.
    """
    counter: Counter = Counter()
    for text, _ in train_data:
        counter.update(simple_tokenizer(text))

    vocab = {"<pad>": 0, "<unk>": 1}
    for token, freq in counter.items():
        if freq >= min_freq:
            vocab[token] = len(vocab)

    return vocab


# ---------------------------------------------------------------------------
# IMDb Dataset Wrapper
# ---------------------------------------------------------------------------

class IMDbDataset(Dataset):
    """PyTorch Dataset for tokenised IMDb reviews."""

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        vocab: Dict[str, int],
        max_length: int,
    ):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = simple_tokenizer(self.texts[idx])[: self.max_length]
        indices = [self.vocab.get(t, self.vocab["<unk>"]) for t in tokens]

        # Pad to max_length
        pad_len = self.max_length - len(indices)
        indices += [self.vocab["<pad>"]] * pad_len

        return (
            torch.tensor(indices, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


# ---------------------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------------------

def _load_split_from_dirs(split_dir: str, label: int) -> List[Tuple[str, int]]:
    """Load all .txt reviews from a single pos/neg directory."""
    data = []
    if not os.path.isdir(split_dir):
        print(f"  Warning: directory not found – {split_dir}")
        return data

    files = [f for f in os.listdir(split_dir) if f.endswith(".txt")]
    for fname in tqdm(files, desc=f"  {os.path.basename(split_dir)}", leave=False):
        try:
            with open(os.path.join(split_dir, fname), "r", encoding="utf-8") as fh:
                data.append((fh.read().strip(), label))
        except Exception as exc:
            print(f"  Skipping {fname}: {exc}")
    return data


def load_imdb_data(dataset_path: str) -> Tuple[List, List]:
    """
    Load IMDb data from *either* cached pickle files or the raw directory tree.

    Pickle files (train.pkl / test.pkl) are written on first load for speed.
    """
    train_pkl = os.path.join(dataset_path, "train.pkl")
    test_pkl = os.path.join(dataset_path, "test.pkl")

    if os.path.exists(train_pkl) and os.path.exists(test_pkl):
        print("Loading dataset from cached pickle files …")
        with open(train_pkl, "rb") as f:
            train_data = pickle.load(f)
        with open(test_pkl, "rb") as f:
            test_data = pickle.load(f)
        print(f"  {len(train_data)} train / {len(test_data)} test samples loaded.")
        return train_data, test_data

    # Raw directory structure
    print("Loading IMDb dataset from directory tree …")
    train_data = (
        _load_split_from_dirs(os.path.join(dataset_path, "train", "pos"), 1)
        + _load_split_from_dirs(os.path.join(dataset_path, "train", "neg"), 0)
    )
    test_data = (
        _load_split_from_dirs(os.path.join(dataset_path, "test", "pos"), 1)
        + _load_split_from_dirs(os.path.join(dataset_path, "test", "neg"), 0)
    )

    if train_data or test_data:
        with open(train_pkl, "wb") as f:
            pickle.dump(train_data, f)
        with open(test_pkl, "wb") as f:
            pickle.dump(test_data, f)
        print(f"  Cached: {len(train_data)} train / {len(test_data)} test samples.")

    return train_data, test_data


def _create_sample_dataset(data_dir: str) -> str:
    """Tiny synthetic dataset – used when the real corpus is unavailable."""
    pos = [
        "This movie was absolutely fantastic! Great acting and storyline.",
        "Amazing film with wonderful characters and beautiful cinematography.",
        "Loved every minute of it. Highly recommended for everyone.",
        "Brilliant performances and an engaging plot that keeps you hooked.",
        "One of the best movies I have seen this year. Outstanding work.",
    ] * 100

    neg = [
        "Terrible movie with poor acting and confusing plot.",
        "Boring and predictable. Waste of time and money.",
        "Disappointing film with weak characters and bad dialogue.",
        "Awful movie that fails to deliver on every level.",
        "Not worth watching. Poor script and direction.",
    ] * 100

    train = [(t, 1) for t in pos[:400]] + [(t, 0) for t in neg[:400]]
    test = [(t, 1) for t in pos[400:]] + [(t, 0) for t in neg[400:]]

    sample_dir = os.path.join(data_dir, "sample_imdb")
    os.makedirs(sample_dir, exist_ok=True)
    with open(os.path.join(sample_dir, "train.pkl"), "wb") as f:
        pickle.dump(train, f)
    with open(os.path.join(sample_dir, "test.pkl"), "wb") as f:
        pickle.dump(test, f)

    print(f"Sample dataset created: {len(train)} train / {len(test)} test samples.")
    return sample_dir


def get_dataset_path(data_dir: str = "imdb_data", tar_path: Optional[str] = None) -> str:
    """
    Resolve and (if necessary) extract the IMDb corpus.

    Priority:
        1. Pre-extracted & cached pickle files.
        2. Local tar.gz archive at *tar_path*.
        3. Synthetic fallback dataset.
    """
    os.makedirs(data_dir, exist_ok=True)
    dataset_path = os.path.join(data_dir, "aclImdb")

    if os.path.exists(os.path.join(dataset_path, "train.pkl")):
        return dataset_path

    default_tar = tar_path or "/mnt/data2/naeem/imdb_data/aclImdb_v1.tar.gz"
    if os.path.exists(default_tar):
        print(f"Extracting IMDb corpus from {default_tar} …")
        with tarfile.open(default_tar, "r:gz") as tar:
            tar.extractall(path=data_dir)
        print("  Extraction complete.")
        return dataset_path

    print("IMDb corpus not found – using synthetic sample dataset.")
    return _create_sample_dataset(data_dir)


def prepare_datasets(
    max_length: int,
    data_dir: str = "imdb_data",
    tar_path: Optional[str] = None,
) -> Tuple[IMDbDataset, IMDbDataset, Dict[str, int]]:
    """
    End-to-end pipeline: locate corpus → load → build vocab → wrap in Dataset.

    Returns:
        train_dataset, test_dataset, vocab
    """
    dataset_path = get_dataset_path(data_dir, tar_path)
    train_data, test_data = load_imdb_data(dataset_path)

    vocab = build_vocab(train_data)

    train_texts, train_labels = zip(*train_data)
    test_texts, test_labels = zip(*test_data)

    train_dataset = IMDbDataset(list(train_texts), list(train_labels), vocab, max_length)
    test_dataset = IMDbDataset(list(test_texts), list(test_labels), vocab, max_length)

    return train_dataset, test_dataset, vocab
