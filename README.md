# Architectural Trade-offs in Transformer Models
### A Controlled Grid Search and Complexity Analysis

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A systematic empirical study of how **input sequence length**, **hidden dimension**, and **number of attention heads** jointly influence the accuracy, generalisation, and computational efficiency of a Transformer encoder on the IMDb binary sentiment task.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Outputs](#outputs)
- [Results Summary](#results-summary)
- [Running Tests](#running-tests)
- [Citation](#citation)

---

## Overview

This project answers six research questions:

| # | Question |
|---|---|
| 1 | How does accuracy scale with parameter count and FLOPs? |
| 2 | How do parameter norms relate to empirical generalisation gaps? |
| 3 | What are the learning dynamics (convergence, gradient flow, LR adaptation)? |
| 4 | How does sample complexity vary across architectures? |
| 5 | What are the independent and interaction effects of each architectural dimension? |
| 6 | How well do theoretical complexity estimates match empirical measurements? |

---

## Project Structure

```
transformer-tradeoffs/
├── main.py                        # Single entry point
│
├── configs/
│   └── default_config.py          # Hyperparameter grid & training settings
│
├── src/
│   ├── model.py                   # TransformerClassifier (model definition)
│   ├── dataset.py                 # IMDb loading, vocab, PyTorch Dataset
│   ├── train.py                   # Training loop & evaluation helpers
│   └── complexity.py              # Theoretical complexity & sample analysis
│
├── experiments/
│   └── run_experiments.py         # Grid search orchestration & CSV export
│
├── analysis/
│   ├── analysis.py                # Scaling laws, generalisation, dynamics
│   ├── visualize.py               # Matplotlib / Seaborn research figures
│   └── report.py                  # Auto-generated Markdown report
│
├── utils/
│   └── helpers.py                 # Seed setting, JSON serialisation
│
├── tests/
│   └── test_components.py         # Pytest unit tests
│
├── results/                       # Auto-created; all CSVs, plots, report
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/your-username/transformer-tradeoffs.git
cd transformer-tradeoffs

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

GPU acceleration is used automatically when CUDA is available.

---

## Quick Start

```bash
python main.py
```

This will:
1. Load / extract the IMDb corpus.
2. Run the full grid search (18 configurations × 10 epochs each).
3. Perform scaling law and generalisation analysis.
4. Generate all plots.
5. Write a Markdown research report.

All outputs land in `results/` with a shared timestamp suffix.

---

## Configuration

Edit `configs/default_config.py` before running:

```python
EXPERIMENT_CONFIG = {
    # Architecture grid
    "input_sizes":     [128, 256, 512],   # Sequence lengths
    "hidden_dims":     [128, 256, 512],   # Transformer d_model
    "attention_heads": [2, 4],            # Must divide hidden_dim

    # Training
    "epochs":          10,
    "batch_size":      32,
    "learning_rate":   1e-3,

    # Data
    "data_dir":        "imdb_data",
    "tar_path":        None,              # Path to local aclImdb_v1.tar.gz

    # Reproducibility
    "seed":            42,
}
```

To run a **quick smoke-test** with smaller grids, reduce `input_sizes` / `hidden_dims` and set `epochs: 2`.

---

## Dataset

The project uses the [Stanford IMDb Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/).

### Option A – Automatic (recommended)

Point `tar_path` to your local copy of `aclImdb_v1.tar.gz`:

```python
"tar_path": "/path/to/aclImdb_v1.tar.gz"
```

The archive is extracted once; subsequent runs load from cached pickle files.

### Option B – Synthetic fallback

If no corpus is found, a small synthetic dataset (800 train / 200 test) is created automatically so the pipeline can still execute end-to-end.

---

## Methodology

### Model

A 2-layer Transformer encoder with:

- **Embedding**: learnable token embedding + learnable positional encoding
- **Encoder**: `num_layers` × (multi-head self-attention + feed-forward, d_ff = 4·d_model)
- **Pooling**: masked global average pooling (padding tokens excluded)
- **Classifier**: Linear → ReLU → Dropout → Linear

### Grid Search

All combinations of `(input_size, hidden_dim, num_heads)` are trained independently with Adam + `ReduceLROnPlateau`.

### Complexity Metrics

| Metric | Formula |
|---|---|
| Total parameters | Counted exactly via `model.count_parameters()` |
| Attention FLOPs/layer | `n²·d + 4·d²` |
| Feed-forward FLOPs/layer | `2·n·d·(4d)` |
| VC dimension (estimate) | Total parameters |
| Frobenius bound | `‖W‖_F / √m` |

### Generalisation Analysis

- Empirical gap: `val_loss − train_loss`
- Pearson correlations between gap and: parameter count, L2 norm, Frobenius-based bound
- Overfitting flag: gap > 75th percentile across all experiments

---

## Outputs

After a full run `results/` contains:

| File | Description |
|---|---|
| `main_results_<ts>.csv` | One row per experiment (accuracy, gap, norms, efficiency) |
| `learning_curves_<ts>.csv` | Per-epoch metrics for all experiments |
| `sample_complexity_<ts>.csv` | Accuracy at 25 % / 50 % / 100 % of training data |
| `parameter_analysis_<ts>.csv` | L2 and spectral norms per layer |
| `analysis_<ts>.json` | Structured analysis results |
| `experiment_config_<ts>.json` | Config snapshot |
| `research_report_<ts>.md` | Auto-generated Markdown report |
| `plots_<ts>/` | PNG figures (scaling laws, heatmaps, learning curves, …) |

---

## Results Summary

*(Populated automatically after running experiments)*

| Configuration | Test Acc | Gen. Gap | Params |
|---|---|---|---|
| Best accuracy | TBD | TBD | TBD |
| Most efficient | TBD | TBD | TBD |

---

## Running Tests

```bash
pytest tests/ -v
```

Tests cover forward-pass shapes, padding masks, vocabulary building, dataset indexing, dataloader batching, and theoretical complexity calculations.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{transformer_tradeoffs_2024,
  title  = {Architectural Trade-offs in Transformer Models:
             A Controlled Grid Search and Complexity Analysis},
  author = {Your Name},
  year   = {2024},
  url    = {https://github.com/your-username/transformer-tradeoffs}
}
```

---

## License

MIT License – see [LICENSE](LICENSE) for details.
