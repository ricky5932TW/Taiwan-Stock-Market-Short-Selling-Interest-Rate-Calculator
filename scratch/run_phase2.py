"""Run the Phase 2 experiment grid + export the best-model bundle."""

from __future__ import annotations

import json
from pathlib import Path

from sbl_calc.modeling.experiment import ExperimentConfig, run_experiment
from sbl_calc.modeling.export import train_and_export

PROC = Path("data/processed")


def main() -> int:
    exp = ExperimentConfig()
    print(f"[experiment] folds grid lookback={exp.lookback_windows} horizons={exp.horizons}")
    results = run_experiment(
        PROC / "features_targets.parquet",
        PROC / "walk_forward_splits.json",
        PROC / "phase2_experiment_results.json",
        exp,
    )
    print(f"point_rows={len(results['point_results'])} quantile_rows={len(results['quantile_results'])}")
    print("[point_summary.by_model]")
    for r in results["point_summary"].get("by_model", []):
        print(
            f"  {r['base_model']:>6} {r['compression']:>4} "
            f"R2={r['mean_r2']:.4f} MAE={r['mean_mae']:.4f} "
            f"pinball50={r['mean_pinball_q50']:.4f} n={r['n']}"
        )
    print("[quantile_summary.by_calibration]")
    for r in results["quantile_summary"].get("by_calibration", []):
        print(
            f"  {r['calibration']:>6} joint_pinball={r['mean_joint_pinball']:.4f} "
            f"crossing={r['mean_crossing_rate']:.4f} calib_err={r['mean_calibration_error']:.4f}"
        )
    bs = results.get("baseline_summary", {}).get("overall", {})
    if bs:
        print("[baseline_summary.overall] (pinball50, lower=better)")
        print(
            f"  naive_persistence={bs['naive_persistence']:.4f} "
            f"rolling_hist_q50={bs['rolling_hist_q50']:.4f} "
            f"target_shuffling={bs['target_shuffling']:.4f}"
        )
    print("[best_per_cell]")
    for c in results["point_summary"].get("best_per_cell", []):
        print(
            f"  L{c['lookback']:>3} H{c['horizon']:>2} -> {c['best_model']}/{c['best_compression']} "
            f"pinball50={c['pinball_q50']:.4f} R2={c['r2']:.4f}"
        )

    print("[export] training + exporting best-model bundle")
    manifest = train_and_export(
        PROC / "features_targets.parquet",
        PROC / "walk_forward_splits.json",
        PROC / "phase2_experiment_results.json",
        PROC / "phase2_model_bundle.joblib",
        exp,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())