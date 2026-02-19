"""
Theoretical Complexity Metrics and Sample Complexity Analysis
"""

import math
from typing import Dict, List, Type

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.train import train_model, evaluate_detailed


# ---------------------------------------------------------------------------
# Theoretical Complexity
# ---------------------------------------------------------------------------

def compute_theoretical_complexity(
    input_size: int,
    hidden_dim: int,
    num_heads: int,
    vocab_size: int,
    num_layers: int = 2,
) -> Dict:
    """
    Estimate parameter count, FLOPs, VC dimension, and memory for a
    Transformer encoder configuration.

    All values are theoretical approximations – see README for derivations.
    """
    embedding_params = vocab_size * hidden_dim + input_size * hidden_dim

    attn_params = 4 * hidden_dim * hidden_dim          # Q, K, V, O
    attn_flops  = input_size ** 2 * hidden_dim + 4 * hidden_dim ** 2

    ff_params = 2 * hidden_dim * (4 * hidden_dim)      # two FC layers
    ff_flops  = input_size * 2 * hidden_dim * (4 * hidden_dim)

    clf_params = hidden_dim * hidden_dim + hidden_dim * 2

    total_params = (
        embedding_params
        + num_layers * (attn_params + ff_params)
        + clf_params
    )
    total_flops = num_layers * (attn_flops + ff_flops)

    vc_estimate = total_params
    sample_complexity = vc_estimate * math.log(vc_estimate + 1)

    return {
        "theoretical_params":        total_params,
        "theoretical_flops":         total_flops,
        "attention_complexity_order": "O(L * n^2 * d)",
        "total_complexity_order":     "O(V*d + L*(d^2 + n^2*d))",
        "estimated_vc_dimension":    vc_estimate,
        "estimated_sample_complexity": sample_complexity,
        "memory_bytes":              total_params * 4,   # float32
    }


# ---------------------------------------------------------------------------
# Sample Complexity Analysis
# ---------------------------------------------------------------------------

def sample_complexity_analysis(
    model_class: Type,
    train_dataset: Dataset,
    test_dataset: Dataset,
    vocab: Dict,
    device: torch.device,
    config: Dict,
    size_fractions: List[float] = (0.25, 0.5, 1.0),
    epochs: int = 3,
    batch_size: int = 32,
) -> List[Dict]:
    """
    Train the model on increasingly large subsets of *train_dataset* and
    measure test performance to characterise sample complexity.

    Args:
        model_class:    Callable that constructs a model given keyword args.
        size_fractions: Fractions of the training set to evaluate at.
        config:         Dict with keys input_size, hidden_dim, num_heads.

    Returns:
        List of result dicts, one per size fraction.
    """
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    results = []

    for frac in size_fractions:
        subset_size = max(1, int(len(train_dataset) * frac))
        indices = torch.randperm(len(train_dataset))[:subset_size]
        subset = Subset(train_dataset, indices)
        train_loader = DataLoader(subset, batch_size=batch_size, shuffle=True)

        model = model_class(
            vocab_size=len(vocab),
            hidden_dim=config["hidden_dim"],
            num_heads=config["num_heads"],
            seq_length=config["input_size"],
        )

        history = train_model(model, train_loader, test_loader, device, epochs=epochs)
        test_metrics = evaluate_detailed(model, test_loader, device)

        results.append(
            {
                "config_id":         f"{config['input_size']}-{config['hidden_dim']}-{config['num_heads']}",
                "dataset_size":      subset_size,
                "size_fraction":     frac,
                "test_accuracy":     test_metrics["accuracy"],
                "final_train_loss":  history["train_loss"][-1],
                "final_val_loss":    history["val_loss"][-1],
                "generalization_gap": history["val_loss"][-1] - history["train_loss"][-1],
            }
        )
        print(
            f"  [sample complexity] fraction={frac:.2f}  "
            f"n={subset_size}  acc={test_metrics['accuracy']:.4f}"
        )

    return results
