"""
Research-Grade Visualizations for the Transformer Architecture Grid Search
"""

import os
from datetime import datetime
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _savefig(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_scaling_laws(main_df: pd.DataFrame, out_dir: str) -> None:
    """Log-log scatter plots for parameter and FLOP scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, x_col, xlabel in zip(
        axes,
        ["num_params", "theoretical_flops"],
        ["Parameters", "Theoretical FLOPs"],
    ):
        ax.loglog(main_df[x_col], main_df["test_accuracy"], "o", alpha=0.65)
        z = np.polyfit(np.log(main_df[x_col]), np.log(main_df["test_accuracy"]), 1)
        xs = np.linspace(main_df[x_col].min(), main_df[x_col].max(), 200)
        ax.loglog(xs, np.exp(np.poly1d(z)(np.log(xs))), "r--", label=f"slope={z[0]:.3f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle("Scaling Laws", fontsize=14, fontweight="bold")
    _savefig(os.path.join(out_dir, "scaling_laws.png"))


def plot_generalization(main_df: pd.DataFrame, out_dir: str) -> None:
    """Generalization gap vs. parameter count and L2 norm."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sc = axes[0].scatter(
        main_df["num_params"],
        main_df["generalization_gap_loss"],
        c=main_df["hidden_dim"],
        cmap="viridis",
        alpha=0.7,
    )
    fig.colorbar(sc, ax=axes[0], label="Hidden Dim")
    axes[0].set_xlabel("Parameters")
    axes[0].set_ylabel("Generalization Gap (loss)")
    axes[0].set_title("Generalization vs. Model Complexity")

    sc2 = axes[1].scatter(
        main_df["l2_norm"],
        main_df["generalization_gap_loss"],
        c=main_df["test_accuracy"],
        cmap="plasma",
        alpha=0.7,
    )
    fig.colorbar(sc2, ax=axes[1], label="Test Accuracy")
    axes[1].set_xlabel("L2 Parameter Norm")
    axes[1].set_ylabel("Generalization Gap (loss)")
    axes[1].set_title("Norm-Based Generalization Analysis")

    fig.suptitle("Generalization Theory", fontsize=14, fontweight="bold")
    _savefig(os.path.join(out_dir, "generalization.png"))


def plot_learning_curves(curves_df: pd.DataFrame, out_dir: str, n_show: int = 6) -> None:
    """Train/val loss and gradient norm for a sample of experiments."""
    exp_ids = sorted(curves_df["experiment_id"].unique())[:n_show]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(exp_ids)))

    for exp_id, color in zip(exp_ids, colors):
        grp = curves_df[curves_df["experiment_id"] == exp_id]
        label = f"exp{exp_id}"
        axes[0].plot(grp["epoch"], grp["train_loss"], "--", color=color, alpha=0.7)
        axes[0].plot(grp["epoch"], grp["val_loss"], "-", color=color, alpha=0.7, label=label)
        axes[1].semilogy(grp["epoch"], grp["gradient_norm"], color=color, alpha=0.7, label=label)

    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Train (dashed) & Val (solid) Loss")
    axes[1].set(xlabel="Epoch", ylabel="Gradient Norm (log)", title="Gradient Dynamics")
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)

    fig.suptitle("Learning Dynamics (sample)", fontsize=14, fontweight="bold")
    _savefig(os.path.join(out_dir, "learning_curves.png"))


def plot_architecture_heatmaps(main_df: pd.DataFrame, out_dir: str) -> None:
    """Heatmaps: accuracy and generalization gap by hidden_dim × input_size."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, col, cmap, label in zip(
        axes,
        ["test_accuracy", "generalization_gap_loss"],
        ["YlOrRd", "RdYlBu_r"],
        ["Mean Test Accuracy", "Mean Generalization Gap"],
    ):
        pivot = main_df.groupby(["hidden_dim", "input_size"])[col].mean().unstack()
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap=cmap, ax=ax)
        ax.set_title(label)
        ax.set_ylabel("Hidden Dimension")
        ax.set_xlabel("Input Size (seq length)")

    fig.suptitle("Architecture Heatmaps", fontsize=14, fontweight="bold")
    _savefig(os.path.join(out_dir, "architecture_heatmaps.png"))


def plot_sample_complexity(sc_df: pd.DataFrame, out_dir: str) -> None:
    """Accuracy vs. training set size per configuration."""
    if sc_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    for cfg_id, grp in sc_df.groupby("config_id"):
        ax.plot(grp["dataset_size"], grp["test_accuracy"], "o-", label=cfg_id, alpha=0.75)

    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Sample Complexity Curves")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)

    fig.suptitle("Sample Complexity Analysis", fontsize=14, fontweight="bold")
    _savefig(os.path.join(out_dir, "sample_complexity.png"))


def plot_efficiency_frontier(main_df: pd.DataFrame, out_dir: str) -> None:
    """Pareto frontier: accuracy vs. parameter count, coloured by training time."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sc1 = axes[0].scatter(
        main_df["test_accuracy"],
        main_df["num_params"],
        c=main_df["training_time"],
        cmap="plasma",
        alpha=0.75,
    )
    fig.colorbar(sc1, ax=axes[0], label="Training Time (s)")
    axes[0].set_xlabel("Test Accuracy")
    axes[0].set_ylabel("Number of Parameters")
    axes[0].set_title("Pareto Frontier")

    # Implicit regularisation score
    reg_score = main_df["test_accuracy"] - main_df["generalization_gap_loss"]
    sc2 = axes[1].scatter(
        main_df["num_params"],
        reg_score,
        c=main_df["hidden_dim"],
        cmap="viridis",
        alpha=0.75,
    )
    fig.colorbar(sc2, ax=axes[1], label="Hidden Dim")
    axes[1].set_xlabel("Number of Parameters")
    axes[1].set_ylabel("Regularisation Score (acc – gap)")
    axes[1].set_title("Implicit Regularisation")

    fig.suptitle("Efficiency & Regularisation", fontsize=14, fontweight="bold")
    _savefig(os.path.join(out_dir, "efficiency_frontier.png"))


def create_all_plots(
    main_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    sc_df: pd.DataFrame,
    out_dir: Optional[str] = None,
) -> str:
    """Generate all figures and save to *out_dir*."""
    if out_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = f"results/plots_{ts}"

    os.makedirs(out_dir, exist_ok=True)

    plot_scaling_laws(main_df, out_dir)
    plot_generalization(main_df, out_dir)
    plot_learning_curves(curves_df, out_dir)
    plot_architecture_heatmaps(main_df, out_dir)
    plot_sample_complexity(sc_df, out_dir)
    plot_efficiency_frontier(main_df, out_dir)

    print(f"All plots saved to '{out_dir}/'")
    return out_dir
