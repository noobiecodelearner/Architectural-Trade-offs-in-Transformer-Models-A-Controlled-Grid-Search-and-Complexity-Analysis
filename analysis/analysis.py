"""
Post-hoc Analysis: Scaling Laws, Generalization Theory, Learning Dynamics,
and Architectural Effects
"""

from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Scaling Laws
# ---------------------------------------------------------------------------

def analyze_scaling_laws(main_df: pd.DataFrame) -> Dict:
    """Fit log-log power law regressions for accuracy vs. parameters/FLOPs/time."""
    log_params = np.log10(main_df["num_params"])
    log_acc    = np.log10(main_df["test_accuracy"])

    def _regress(x, y):
        slope, intercept, r, p, se = stats.linregress(x, y)
        return {"slope": slope, "intercept": intercept, "r_squared": r ** 2, "p_value": p}

    param_scaling = _regress(log_params, log_acc)
    print(
        f"[Scaling] Accuracy ∝ Params^{param_scaling['slope']:.3f}  "
        f"R²={param_scaling['r_squared']:.3f}"
    )

    flop_scaling = _regress(np.log10(main_df["theoretical_flops"]), log_acc)
    time_scaling = _regress(log_params, np.log10(main_df["training_time"]))
    mem_scaling  = _regress(log_params, np.log10(main_df["num_params"] * 4))

    return {
        "parameter_scaling":    param_scaling,
        "computational_scaling": flop_scaling,
        "time_scaling":         time_scaling,
        "memory_scaling":       mem_scaling,
    }


# ---------------------------------------------------------------------------
# Generalization Theory
# ---------------------------------------------------------------------------

def analyze_generalization(main_df: pd.DataFrame) -> Dict:
    """
    Examine correlations between model complexity / parameter norms and
    the empirical generalisation gap.
    """
    gap = main_df["generalization_gap_loss"]

    # Norm-based bound proxy: Frobenius / sqrt(n_experiments)
    main_df = main_df.copy()
    main_df["theoretical_gen_bound"] = main_df["frobenius_norm"] / np.sqrt(len(main_df))

    correlations = {
        "gap_vs_params":   gap.corr(main_df["num_params"]),
        "gap_vs_l2_norm":  gap.corr(main_df["l2_norm"]),
        "gap_vs_frob_bound": gap.corr(main_df["theoretical_gen_bound"]),
    }

    overfitting_threshold = gap.quantile(0.75)
    overfitting_mask      = gap > overfitting_threshold
    overfitting_rate      = overfitting_mask.mean()

    # Best implicitly regularised configs
    main_df["reg_score"] = main_df["test_accuracy"] - gap
    arch_scores = (
        main_df.groupby(["input_size", "hidden_dim", "num_heads"])["reg_score"]
        .mean()
        .reset_index()
        .nlargest(5, "reg_score")
    )

    print(f"[Generalization] Overfitting rate: {overfitting_rate:.1%}")
    for _, row in arch_scores.iterrows():
        print(
            f"  {row['input_size']}-{row['hidden_dim']}-{row['num_heads']} "
            f"reg_score={row['reg_score']:.4f}"
        )

    return {
        "correlations":            correlations,
        "overfitting_rate":        overfitting_rate,
        "overfitting_threshold":   overfitting_threshold,
        "best_regularized_configs": arch_scores.to_dict("records"),
    }


# ---------------------------------------------------------------------------
# Learning Dynamics
# ---------------------------------------------------------------------------

def analyze_learning_dynamics(curves_df: pd.DataFrame) -> Dict:
    """Convergence rates, gradient dynamics, and LR adaptation."""
    convergence_rows = []

    for exp_id, grp in curves_df.groupby("experiment_id"):
        losses = grp["train_loss"].values
        epochs = grp["epoch"].values
        if len(grp) > 2 and np.all(losses > 0):
            slope, _, r, _, _ = stats.linregress(epochs, np.log(losses))
            convergence_rows.append(
                {
                    "experiment_id":   exp_id,
                    "convergence_rate":  -slope,
                    "r_squared":         r ** 2,
                    "input_size":        grp["input_size"].iloc[0],
                    "hidden_dim":        grp["hidden_dim"].iloc[0],
                    "num_heads":         grp["num_heads"].iloc[0],
                }
            )

    conv_df = pd.DataFrame(convergence_rows)
    avg_conv_rate = conv_df["convergence_rate"].mean() if len(conv_df) else 0.0

    # Gradient norm change
    first_gn = curves_df.groupby("experiment_id")["gradient_norm"].first()
    last_gn  = curves_df.groupby("experiment_id")["gradient_norm"].last()
    grad_ratio = (last_gn / first_gn.replace(0, np.nan)).mean()

    # LR adaptation
    lr_ratio = curves_df.groupby("experiment_id").apply(
        lambda g: g["learning_rate"].iloc[0] / g["learning_rate"].iloc[-1]
        if g["learning_rate"].iloc[-1] > 0 else 1.0
    ).mean()

    print(f"[Dynamics] Avg convergence rate: {avg_conv_rate:.4f}")
    print(f"[Dynamics] Grad norm ratio (final/initial): {grad_ratio:.3f}")

    return {
        "average_convergence_rate": avg_conv_rate,
        "gradient_norm_ratio":      float(grad_ratio),
        "average_lr_adaptation":    float(lr_ratio),
        "convergence_df":           conv_df,
    }


# ---------------------------------------------------------------------------
# Architectural Effects
# ---------------------------------------------------------------------------

def analyze_architectural_effects(main_df: pd.DataFrame) -> Dict:
    """Tabulate and print per-factor marginal effects."""

    def _summarise(group_col):
        return (
            main_df.groupby(group_col)
            .agg(
                mean_acc=("test_accuracy",         "mean"),
                std_acc =("test_accuracy",         "std"),
                mean_gap=("generalization_gap_loss","mean"),
                mean_time=("training_time",        "mean"),
                mean_params=("num_params",         "mean"),
            )
            .round(4)
        )

    input_effects  = _summarise("input_size")
    hidden_effects = _summarise("hidden_dim")
    heads_effects  = _summarise("num_heads")

    print("\n[Architecture] Input size effects:")
    print(input_effects.to_string())
    print("\n[Architecture] Hidden dim effects:")
    print(hidden_effects.to_string())
    print("\n[Architecture] Attention heads effects:")
    print(heads_effects.to_string())

    # Interaction effects
    interaction = (
        main_df.groupby(["input_size", "hidden_dim", "num_heads"])
        .agg(
            mean_acc=("test_accuracy",          "mean"),
            mean_gap=("generalization_gap_loss", "mean"),
            mean_params=("num_params",           "mean"),
        )
        .reset_index()
    )

    return {
        "input_size_effects":      input_effects.to_dict(),
        "hidden_dim_effects":      hidden_effects.to_dict(),
        "attention_heads_effects": heads_effects.to_dict(),
        "interaction_effects":     interaction.to_dict("records"),
        "top5_accuracy":           interaction.nlargest(5, "mean_acc").to_dict("records"),
    }
