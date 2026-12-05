# Research Handoff Package — 股票出借利息計算機 (Phase 4)

This directory is the structured handoff package for the external writing agent.
It contains research content materials, experiment & ablation data tables,
figures with captions, and a discussion section — ready for article authoring.

## Structure

```text
research/
├── README.md                      # This file — handoff overview & usage guide
├── sections/
│   ├── model_validity.md          # Model validity research content (EVAL-01)
│   ├── cross_horizon.md           # Cross-horizon relationship content (EVAL-02)
│   └── methodology.md             # Methodology (data pipeline, Walk-Forward, evaluation)
├── tables/
│   ├── model_validity.csv         # Lookback × Horizon Pinball Loss improvement rate
│   ├── cross_horizon.csv          # Cross-horizon violation metrics
│   ├── model_ablation.csv         # Feature compression before/after ablation
│   └── consolidated_results.csv   # Consolidated experiment results
├── figures/
│   ├── *.png                      # All experiment figures (EVAL-01 + EVAL-02)
│   └── captions.md                # Figure captions with mathematical meaning
├── discussion.md                  # Discussion incl. two stated limitations
└── README.md                      # (this file)
```

## Usage for the writing agent

1. Read `discussion.md` first for the two explicit limitations (3-year data
   window; no limit-order book microstructure).
2. Each `sections/*.md` file references its corresponding `tables/*.csv` and
   `figures/*.png` by relative path.
3. `figures/captions.md` provides captions with mathematical interpretation
   and Phase 3 linkage for every figure.
4. `consolidated_results.csv` aggregates all key metrics across experiments.

## Source traceability

- `tables/model_validity.csv` ← EVAL-01 (04-01) `src/eval/pinball_loss.py`
- `tables/cross_horizon.csv` ← EVAL-02 (04-02) `src/eval/cross_horizon_violation.py`
- `tables/model_ablation.csv` ← EVAL-01 feature attribution before/after compression
- `tables/consolidated_results.csv` ← aggregation of 04-01 + 04-02 outputs
- `figures/*.png` ← `src/eval/plots.py` + `src/eval/plots_cross_horizon.py`
- `sections/*.md` ← written from EVAL-01/EVAL-02 outputs

## Constraints (read before authoring)

- **Data window**: full-market ~3 years (2021-12-06 to 2025-11-28) of TWSE
  SBL public lending trade data. Cannot cover longer horizons.
- **No limit-order book**: only executed rates & volumes are public; no
  unfilled quote microstructure is available.
- **No final article**: this package provides structured input material only.
  The writing agent authors the final article directly from these materials.
