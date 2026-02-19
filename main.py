"""
Entry Point
Architectural Trade-offs in Transformer Models: A Controlled Grid Search
"""

import json

import torch

from configs.default_config import EXPERIMENT_CONFIG
from experiments.run_experiments import run_grid_search, save_results
from analysis.analysis import (
    analyze_scaling_laws,
    analyze_generalization,
    analyze_learning_dynamics,
    analyze_architectural_effects,
)
from analysis.visualize import create_all_plots
from analysis.report import generate_report
from utils.helpers import set_seed, convert_for_json


def main():
    print("=" * 70)
    print("Architectural Trade-offs in Transformer Models")
    print("Controlled Grid Search and Complexity Analysis")
    print("=" * 70)

    cfg = EXPERIMENT_CONFIG
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}  |  device: {device}")

    # ── Grid search ────────────────────────────────────────────────────────
    print("\n[1/5] Running grid search experiments …")
    main_df, curves_df, sc_df, param_df = run_grid_search(cfg)
    ts = save_results(main_df, curves_df, sc_df, param_df, cfg["results_dir"])

    # ── Analysis ───────────────────────────────────────────────────────────
    print("\n[2/5] Scaling laws …")
    scaling = analyze_scaling_laws(main_df)

    print("\n[3/5] Generalisation theory …")
    generalisation = analyze_generalization(main_df)

    print("\n[4/5] Learning dynamics …")
    dynamics = analyze_learning_dynamics(curves_df)

    print("\n       Architectural effects …")
    architectural = analyze_architectural_effects(main_df)

    # ── Visualisations ─────────────────────────────────────────────────────
    print("\n[4/5] Generating plots …")
    plots_dir = f"{cfg['results_dir']}/plots_{ts}"
    create_all_plots(main_df, curves_df, sc_df, out_dir=plots_dir)

    # ── Report ─────────────────────────────────────────────────────────────
    print("\n[5/5] Writing report …")
    generate_report(
        main_df, scaling, generalisation, dynamics, architectural,
        out_dir=cfg["results_dir"],
    )

    # ── Persist analysis JSON ──────────────────────────────────────────────
    analysis_blob = {
        "scaling_laws":          scaling,
        "generalisation_theory": generalisation,
        "learning_dynamics":     {
            k: v for k, v in dynamics.items() if k != "convergence_df"
        },
        "architectural_effects": architectural,
        "experiment_summary": {
            "total_experiments":  len(main_df),
            "best_accuracy":      float(main_df["test_accuracy"].max()),
            "avg_gen_gap":        float(main_df["generalization_gap_loss"].mean()),
        },
    }

    json_path = f"{cfg['results_dir']}/analysis_{ts}.json"
    with open(json_path, "w") as f:
        json.dump(convert_for_json(analysis_blob), f, indent=2)

    print(f"\n✅ Done. All outputs in '{cfg['results_dir']}/'")
    print(f"   Timestamp: {ts}")
    print(f"   Best accuracy: {main_df['test_accuracy'].max():.4f}")
    print(f"   Avg gen. gap:  {main_df['generalization_gap_loss'].mean():.4f}")


if __name__ == "__main__":
    main()
