"""
Default Experiment Configuration
Modify this file to adjust the grid search parameters.
"""

EXPERIMENT_CONFIG = {
    # ── Architecture grid ──────────────────────────────────────────────────
    "input_sizes":      [128, 256, 512],   # Sequence lengths (tokens)
    "hidden_dims":      [128, 256, 512],   # Transformer d_model
    "attention_heads":  [2, 4],            # Must divide hidden_dim evenly

    # ── Training ───────────────────────────────────────────────────────────
    "epochs":           10,
    "batch_size":       32,
    "learning_rate":    1e-3,
    "dropout":          0.1,
    "num_layers":       2,                 # Encoder depth (fixed)

    # ── Data ───────────────────────────────────────────────────────────────
    "data_dir":         "imdb_data",
    "tar_path":         None,              # Override to point at local .tar.gz
    "vocab_min_freq":   5,

    # ── Reproducibility ────────────────────────────────────────────────────
    "seed":             42,

    # ── Outputs ────────────────────────────────────────────────────────────
    "results_dir":      "results",
}
