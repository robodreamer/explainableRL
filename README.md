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

## Quadruped experiment (Ant-v5)

Install extras:

```bash
uv sync --extra quadruped
```

Run script (train/distill/tune/plot):

```bash
uv run python scripts/quadruped_ant_experiment.py \
  --timesteps 80000 --samples 8000 --eval-episodes 5 \
  --artifact-dir artifacts/quadruped_ant
```

For a quick smoke run:

```bash
uv run python scripts/quadruped_ant_experiment.py \
  --timesteps 5000 --samples 1000 --eval-episodes 2 \
  --artifact-dir artifacts/quadruped_ant_smoke
```

Outputs include:
- `feature_heatmap.png` (which observations drive each joint)
- `action_parity_joint0.png`
- `gain_sweep.png` + `gain_sweep.csv`
- `reward_comparison.png`
- `gbm_action_<joint>_trees.csv` (full tree exports)

Notebook:
- `notebooks/quadruped_ant_explainable_walkthrough.ipynb`

## Open the notebook walkthroughs

```bash
uv sync --extra notebook --extra interpret --extra quadruped
uv run jupyter lab
```

Notebooks:
- `notebooks/explainable_model_tuning_walkthrough.ipynb`
- `notebooks/quadruped_ant_explainable_walkthrough.ipynb`

## Run with symbolic regression (PySR)

```bash
uv sync --extra symbolic
uv run python distill_policy.py --symbolic
```

PySR may download/manage a Julia runtime on first use, which can take a while.

## Faster smoke test (Pendulum)

```bash
uv run python distill_policy.py --timesteps 2000 --samples 1000 --episodes 3
```
