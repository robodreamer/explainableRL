# Explainable RL Distillation (uv)

## Setup

```bash
uv venv
uv sync
```

## Run (GBM only)

```bash
uv run python distill_policy.py
```

## Run with EBM + PDP plots + GBM tree export

```bash
uv sync --extra interpret
uv run python distill_policy.py --ebm --export-gbm-trees --artifact-dir artifacts
```

This writes:
- `artifacts/gbm_trees.csv` from `gbm.booster_.trees_to_dataframe()`
- `artifacts/ebm_pdp_*.png` partial-dependence style plots from EBM global explanations

## Generate the full explainability walkthrough plots

```bash
uv run python scripts/generate_explainable_walkthrough_assets.py \
  --timesteps 3000 --samples 1500 --eval-episodes 5 --ebm \
  --artifact-dir artifacts/walkthrough
```

This writes:
- `artifacts/walkthrough/feature_importance.png`
- `artifacts/walkthrough/action_parity.png`
- `artifacts/walkthrough/tuning_sweep.png`
- `artifacts/walkthrough/reward_comparison.png`
- `artifacts/walkthrough/torque_trace.png`
- `artifacts/walkthrough/gbm_trees.csv`
- `artifacts/walkthrough/tuning_sweep.csv`
- `artifacts/walkthrough/summary.json`

## Open the notebook walkthrough

```bash
uv sync --extra notebook --extra interpret
uv run jupyter lab
```

Notebook path:
- `notebooks/explainable_model_tuning_walkthrough.ipynb`

## Run with symbolic regression (PySR)

```bash
uv sync --extra symbolic
uv run python distill_policy.py --symbolic
```

PySR may download/manage a Julia runtime on first use, which can take a while.

## Faster smoke test

```bash
uv run python distill_policy.py --timesteps 2000 --samples 1000 --episodes 3
```
