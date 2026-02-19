"""
Main Experiment Runner
Grid search over (input_size × hidden_dim × num_heads) configurations.
"""

import itertools
import json
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import prepare_datasets
from src.model import TransformerClassifier
from src.train import train_model, evaluate_detailed
from src.complexity import compute_theoretical_complexity, sample_complexity_analysis
from configs.default_config import EXPERIMENT_CONFIG


def run_grid_search(cfg: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute full grid search and return four result DataFrames:
        main_df, learning_curves_df, sample_complexity_df, parameter_analysis_df
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    input_sizes  = cfg["input_sizes"]
    hidden_dims  = cfg["hidden_dims"]
    num_heads_list = cfg["attention_heads"]
    epochs       = cfg["epochs"]
    batch_size   = cfg["batch_size"]
    lr           = cfg["learning_rate"]

    # Pre-load datasets once per sequence length
    print("Loading datasets …")
    datasets: Dict[int, Tuple] = {}
    vocabs:   Dict[int, Dict]  = {}
    for seq_len in input_sizes:
        train_ds, test_ds, vocab = prepare_datasets(seq_len)
        datasets[seq_len] = (train_ds, test_ds)
        vocabs[seq_len]   = vocab

    main_results:        List[Dict] = []
    learning_curve_rows: List[Dict] = []
    sample_rows:         List[Dict] = []
    param_rows:          List[Dict] = []

    configs = list(itertools.product(input_sizes, hidden_dims, num_heads_list))
    total   = len(configs)

    for exp_id, (input_size, hidden_dim, num_heads) in enumerate(configs, start=1):
        print(f"\n{'='*70}")
        print(f"Experiment {exp_id}/{total}  |  "
              f"seq={input_size}  hidden={hidden_dim}  heads={num_heads}")
        print(f"{'='*70}")

        train_ds, test_ds = datasets[input_size]
        vocab = vocabs[input_size]

        # Train / val split
        n_train = int(0.8 * len(train_ds))
        n_val   = len(train_ds) - n_train
        train_sub, val_sub = torch.utils.data.random_split(train_ds, [n_train, n_val])

        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,  num_workers=2)
        val_loader   = DataLoader(val_sub,   batch_size=batch_size, shuffle=False, num_workers=2)
        test_loader  = DataLoader(test_ds,   batch_size=batch_size, shuffle=False, num_workers=2)

        model = TransformerClassifier(
            vocab_size=len(vocab),
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            seq_length=input_size,
        )

        theoretical = compute_theoretical_complexity(input_size, hidden_dim, num_heads, len(vocab))
        n_params     = model.count_parameters()

        t0 = time.time()
        history = train_model(model, train_loader, val_loader, device, epochs=epochs, lr=lr)
        train_time = time.time() - t0

        test_metrics    = evaluate_detailed(model, test_loader, device)
        final_norms     = model.get_parameter_norms()

        # ── Sample complexity (subset of all configs) ──────────────────────
        sc_config = {"input_size": input_size, "hidden_dim": hidden_dim, "num_heads": num_heads}
        sc_results = sample_complexity_analysis(
            TransformerClassifier, train_ds, test_ds, vocab, device, sc_config
        )
        sample_rows.extend(sc_results)

        # ── Assemble main result row ───────────────────────────────────────
        acc = test_metrics["accuracy"]
        gen_gap = history["val_loss"][-1] - history["train_loss"][-1]

        row = {
            "experiment_id":            exp_id,
            "timestamp":                datetime.now().isoformat(),
            "input_size":               input_size,
            "hidden_dim":               hidden_dim,
            "num_heads":                num_heads,
            "vocab_size":               len(vocab),
            # Parameters
            "num_params":               n_params,
            "theoretical_params":       theoretical["theoretical_params"],
            "theoretical_flops":        theoretical["theoretical_flops"],
            "estimated_vc_dimension":   theoretical["estimated_vc_dimension"],
            "estimated_sample_complexity": theoretical["estimated_sample_complexity"],
            # Performance
            "test_accuracy":            acc,
            "test_precision":           test_metrics["precision"],
            "test_recall":              test_metrics["recall"],
            "test_f1":                  test_metrics["f1_score"],
            "final_train_loss":         history["train_loss"][-1],
            "final_val_loss":           history["val_loss"][-1],
            "final_train_acc":          history["train_acc"][-1],
            "final_val_acc":            history["val_acc"][-1],
            # Generalization
            "generalization_gap_loss":  gen_gap,
            "generalization_gap_acc":   history["train_acc"][-1] - history["val_acc"][-1],
            "val_test_gap":             abs(history["val_acc"][-1] - acc),
            # Training dynamics
            "training_time":            train_time,
            "final_gradient_norm":      history["gradient_norms"][-1],
            "final_parameter_norm":     history["parameter_norms"][-1],
            "final_learning_rate":      history["learning_rates"][-1],
            "convergence_rate":         float(np.mean(history["convergence_metrics"][-3:])),
            # Norms
            "l2_norm":                  final_norms["l2_norm"],
            "frobenius_norm":           final_norms["frobenius_norm"],
            # Efficiency
            "params_per_accuracy":      n_params / acc if acc > 0 else float("inf"),
            "time_per_accuracy":        train_time / acc if acc > 0 else float("inf"),
            "flops_per_accuracy":       theoretical["theoretical_flops"] / acc if acc > 0 else float("inf"),
        }
        main_results.append(row)

        # ── Learning curve rows ────────────────────────────────────────────
        for epoch_idx, _ in enumerate(history["train_loss"]):
            learning_curve_rows.append(
                {
                    "experiment_id":   exp_id,
                    "epoch":           epoch_idx + 1,
                    "train_loss":      history["train_loss"][epoch_idx],
                    "val_loss":        history["val_loss"][epoch_idx],
                    "train_acc":       history["train_acc"][epoch_idx],
                    "val_acc":         history["val_acc"][epoch_idx],
                    "gradient_norm":   history["gradient_norms"][epoch_idx],
                    "parameter_norm":  history["parameter_norms"][epoch_idx],
                    "learning_rate":   history["learning_rates"][epoch_idx],
                    "convergence_metric": history["convergence_metrics"][epoch_idx],
                    "input_size":      input_size,
                    "hidden_dim":      hidden_dim,
                    "num_heads":       num_heads,
                }
            )

        # ── Parameter norm rows ────────────────────────────────────────────
        for name, norm in final_norms["layer_norms"].items():
            param_rows.append(
                {
                    "experiment_id": exp_id, "layer_name": name,
                    "norm_type": "l2", "parameter_norm": norm,
                    "input_size": input_size, "hidden_dim": hidden_dim, "num_heads": num_heads,
                }
            )
        for name, norm in final_norms["spectral_norms"].items():
            param_rows.append(
                {
                    "experiment_id": exp_id, "layer_name": name,
                    "norm_type": "spectral", "parameter_norm": norm,
                    "input_size": input_size, "hidden_dim": hidden_dim, "num_heads": num_heads,
                }
            )

        print(f"  ✓ acc={acc:.4f}  gen_gap={gen_gap:.4f}  time={train_time:.1f}s")

    return (
        pd.DataFrame(main_results),
        pd.DataFrame(learning_curve_rows),
        pd.DataFrame(sample_rows),
        pd.DataFrame(param_rows),
    )


def save_results(
    main_df, curves_df, sc_df, param_df, results_dir: str = "results"
) -> str:
    """Persist all DataFrames to CSV and return a shared timestamp string."""
    import os
    os.makedirs(results_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    main_df.to_csv(f"{results_dir}/main_results_{ts}.csv",        index=False)
    curves_df.to_csv(f"{results_dir}/learning_curves_{ts}.csv",   index=False)
    sc_df.to_csv(f"{results_dir}/sample_complexity_{ts}.csv",     index=False)
    param_df.to_csv(f"{results_dir}/parameter_analysis_{ts}.csv", index=False)

    cfg_path = f"{results_dir}/experiment_config_{ts}.json"
    with open(cfg_path, "w") as f:
        json.dump(
            {
                "timestamp":      ts,
                "total_experiments": len(main_df),
                "config":         EXPERIMENT_CONFIG,
            },
            f,
            indent=2,
        )

    print(f"\nResults saved to '{results_dir}/' with timestamp {ts}")
    return ts


if __name__ == "__main__":
    main_df, curves_df, sc_df, param_df = run_grid_search(EXPERIMENT_CONFIG)
    ts = save_results(main_df, curves_df, sc_df, param_df)

    print("\n📊 SUMMARY")
    print(f"  Experiments:   {len(main_df)}")
    print(f"  Best accuracy: {main_df['test_accuracy'].max():.4f}")
    print(f"  Avg gen. gap:  {main_df['generalization_gap_loss'].mean():.4f}")
