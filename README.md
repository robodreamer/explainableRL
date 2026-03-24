# Explainable RL Distillation

This project explores a practical workflow for making reinforcement learning (RL) policies easier to inspect and tune.

Instead of treating a trained neural policy as a black box, we:
1. Train or load a PPO expert policy.
2. Distill the expert's behavior into an interpretable surrogate (GBM, optionally EBM and symbolic models).
3. Visualize what the surrogate learned.
4. Adjust a small set of human-readable parameters to change behavior without retraining the original RL policy.

The repo currently includes two tracks:
- Pendulum (minimal, fast, concept-first).
- Ant-v5 (quadruped-like locomotion with multi-joint actions).

## Why this repo exists

Deep RL can produce strong controllers, but debugging and behavior shaping can be hard after training.

This repo is meant to demonstrate a middle ground:
- Keep the performance benefits of RL experts.
- Add interpretable surrogate layers for analysis and rapid retuning.
- Run fast "what if" experiments by changing explicit parameters (gain, damping, per-joint scaling), not retraining end-to-end every time.

## Core ideas

The key object is a policy mapping:
- Input: observation vector `s_t`
- Output: action vector `a_t`

We approximate the expert mapping `a = pi_expert(s)` with explainable models:
- GBM (`LightGBM`): split-based, feature-importance friendly, tree export available.
- EBM (`interpret`): additive terms with global explanations and partial dependence style plots.
- Symbolic regression (`PySR`, optional): compact equation search for human-readable formulas.

After distillation, we apply a lightweight tunable layer around surrogate actions, for example:
- `a_tuned = gain * a_model + bias - vel_damping * velocity_terms`

This lets you tune behavior directly and evaluate impact immediately.

## Repository layout

- `distill_policy.py`: baseline end-to-end pipeline on `Pendulum-v1`.
- `scripts/generate_explainable_walkthrough_assets.py`: richer pendulum plots and tuning sweep assets.
- `scripts/quadruped_ant_experiment.py`: `Ant-v5` multi-action distillation + tuning + plots.
- `notebooks/explainable_model_tuning_walkthrough.ipynb`: pendulum walkthrough notebook.
- `notebooks/quadruped_ant_explainable_walkthrough.ipynb`: quadruped walkthrough notebook.
- `artifacts/`: generated plots, CSVs, summaries, and optional saved experts.

## Environment setup (uv)

```bash
uv venv
uv sync
```

Optional extras:
- `--extra interpret` for EBM explainability.
- `--extra symbolic` for PySR symbolic regression.
- `--extra notebook` for Jupyter workflows.
- `--extra quadruped` for MuJoCo-based Ant experiments.

## Quickstart paths

### 1) Minimal pendulum run (GBM)

```bash
uv run python distill_policy.py
```

### 2) Pendulum with EBM + tree export

```bash
uv sync --extra interpret
uv run python distill_policy.py --ebm --export-gbm-trees --artifact-dir artifacts
```

Main outputs:
- `artifacts/gbm_trees.csv`
- `artifacts/ebm_pdp_*.png`

### 3) Full pendulum visualization walkthrough

```bash
uv run python scripts/generate_explainable_walkthrough_assets.py \
  --timesteps 3000 --samples 1500 --eval-episodes 5 --ebm \
  --artifact-dir artifacts/walkthrough
```

Outputs include:
- `feature_importance.png`
- `action_parity.png`
- `tuning_sweep.png`
- `reward_comparison.png`
- `torque_trace.png`
- `gbm_trees.csv`
- `tuning_sweep.csv`
- `summary.json`

### 4) Quadruped-like locomotion (Ant-v5)

Install MuJoCo extra:

```bash
uv sync --extra quadruped
```

Run full Ant experiment:

```bash
uv run python scripts/quadruped_ant_experiment.py \
  --timesteps 80000 --samples 8000 --eval-episodes 5 \
  --artifact-dir artifacts/quadruped_ant
```

Fast smoke run:

```bash
uv run python scripts/quadruped_ant_experiment.py \
  --timesteps 5000 --samples 1000 --eval-episodes 2 \
  --artifact-dir artifacts/quadruped_ant_smoke
```

Outputs include:
- `feature_heatmap.png` (observation importance by action/joint)
- `action_parity_joint0.png`
- `gain_sweep.png` and `gain_sweep.csv`
- `reward_comparison.png`
- `gbm_action_<joint>_trees.csv`
- `summary.json`

## Notebooks

Launch Jupyter:

```bash
uv sync --extra notebook --extra interpret --extra quadruped
uv run jupyter lab
```

Open:
- `notebooks/explainable_model_tuning_walkthrough.ipynb`
- `notebooks/quadruped_ant_explainable_walkthrough.ipynb`

## Tuning intuition (high-level)

Common knobs and what they typically do:
- `global_gain`: scales action amplitude. Higher can improve responsiveness but risks instability.
- `joint_gains`: per-joint control authority. Useful for gait balance and asymmetry correction.
- `bias`: steady offset per action or globally. Can counter persistent drift.
- `vel_damping`: penalizes high velocity behavior. Often smooths oscillations, may reduce agility.

Recommended practical loop:
1. Distill from expert.
2. Validate parity and reward baseline.
3. Sweep one knob at a time.
4. Compare reward plus trajectory-level behavior plots.
5. Keep conservative values where performance is robust across seeds.

## Notes and caveats

- Results depend heavily on expert quality and distillation dataset coverage.
- Tiny smoke runs are for wiring checks, not benchmark performance.
- MuJoCo-based experiments may vary across machines and CPU/GPU setups.
- Symbolic regression (`PySR`) may download/manage a Julia runtime on first use.

## References and useful reading

Core libraries/docs:
- Gymnasium: https://gymnasium.farama.org/
- Stable-Baselines3: https://stable-baselines3.readthedocs.io/
- LightGBM: https://lightgbm.readthedocs.io/
- InterpretML / EBM: https://interpret.ml/
- PySR: https://ai.damtp.cam.ac.uk/pysr/
- MuJoCo: https://mujoco.readthedocs.io/

Background papers and concepts:
- Policy distillation (Rusu et al., 2015): https://arxiv.org/abs/1511.06295
- Explainable Boosting Machine (Nori et al., 2019): https://www.microsoft.com/en-us/research/publication/interpretml/
- Symbolic regression with PySR / AI Feynman line of work: https://arxiv.org/abs/2006.11287
