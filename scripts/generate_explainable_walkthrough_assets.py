import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from stable_baselines3 import PPO

from distill_policy import (
    export_gbm_trees,
    make_vec_env,
    train_expert,
    collect_dataset,
    train_gbm,
    maybe_train_ebm,
    rollout,
)


@dataclass
class TunableGBMController:
    gbm: LGBMRegressor
    gain: float = 1.0
    bias: float = 0.0
    vel_damping: float = 0.0
    sin_gain: float = 0.0
    cos_gain: float = 0.0

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        base = np.asarray(self.gbm.predict(x, validate_features=False)).reshape(-1)

        tuned = (
            self.gain * base
            + self.bias
            + self.cos_gain * x[:, 0]
            + self.sin_gain * x[:, 1]
            - self.vel_damping * x[:, 2]
        )
        return tuned.reshape(-1, 1)


def predict_actions(controller, x: np.ndarray) -> np.ndarray:
    if isinstance(controller, PPO):
        actions, _ = controller.predict(x, deterministic=True)
        return np.asarray(actions).reshape(-1)
    return np.asarray(controller.predict(x)).reshape(-1)


def evaluate_episode_trace(controller, env_id: str, max_steps: int = 250):
    env = gym.make(env_id)
    action_low = env.action_space.low
    action_high = env.action_space.high

    obs, _ = env.reset(seed=42)

    traces = {
        "theta": [],
        "theta_dot": [],
        "action": [],
        "reward": [],
    }

    for _ in range(max_steps):
        if isinstance(controller, PPO):
            action, _ = controller.predict(obs, deterministic=True)
            action = np.asarray(action).reshape(-1)
        else:
            action = np.asarray(controller.predict(obs.reshape(1, -1))).reshape(-1)

        action = np.clip(action, action_low, action_high)

        traces["theta"].append(float(np.arctan2(obs[1], obs[0])))
        traces["theta_dot"].append(float(obs[2]))
        traces["action"].append(float(action[0]))

        obs, reward, terminated, truncated, _ = env.step(action)
        traces["reward"].append(float(reward))

        if terminated or truncated:
            break

    env.close()
    return traces


def plot_feature_importance(gbm: LGBMRegressor, output_path: Path) -> None:
    labels = ["cos(theta)", "sin(theta)", "theta_dot"]
    importances = gbm.feature_importances_

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, importances, color=["#2A9D8F", "#E9C46A", "#F4A261"])
    ax.set_title("GBM Feature Importances")
    ax.set_ylabel("Split importance")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_action_parity(expert: PPO, gbm: LGBMRegressor, x: np.ndarray, output_path: Path) -> None:
    sample = min(2000, x.shape[0])
    idx = np.linspace(0, x.shape[0] - 1, sample).astype(int)
    x_sample = x[idx]

    expert_actions = predict_actions(expert, x_sample)
    gbm_actions = predict_actions(gbm, x_sample)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(expert_actions, gbm_actions, s=8, alpha=0.35, color="#457B9D")

    low = float(min(expert_actions.min(), gbm_actions.min()))
    high = float(max(expert_actions.max(), gbm_actions.max()))
    ax.plot([low, high], [low, high], "--", color="#E63946", linewidth=1)

    ax.set_title("Action Parity: Expert vs GBM")
    ax.set_xlabel("Expert action")
    ax.set_ylabel("GBM action")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def sweep_velocity_damping(
    gbm: LGBMRegressor,
    env_id: str,
    values: np.ndarray,
    episodes: int,
) -> pd.DataFrame:
    rows = []
    for value in values:
        controller = TunableGBMController(gbm=gbm, vel_damping=float(value))
        reward = rollout(controller, env_id=env_id, n_episodes=episodes)
        rows.append({"vel_damping": float(value), "mean_reward": float(reward)})

    return pd.DataFrame(rows)


def plot_tuning_sweep(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["vel_damping"], df["mean_reward"], marker="o", color="#264653")

    best_row = df.loc[df["mean_reward"].idxmax()]
    ax.scatter(
        [best_row["vel_damping"]],
        [best_row["mean_reward"]],
        color="#E63946",
        s=45,
        label=f"best={best_row['vel_damping']:.2f}",
    )

    ax.set_title("Policy Tuning Without PPO Retraining")
    ax.set_xlabel("vel_damping parameter")
    ax.set_ylabel("Mean episode reward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_reward_comparison(scores: dict[str, float], output_path: Path) -> None:
    labels = list(scores.keys())
    values = [scores[label] for label in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=["#577590", "#43AA8B", "#F3722C"][: len(labels)])
    ax.set_title("Controller Reward Comparison")
    ax.set_ylabel("Mean episode reward")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_torque_trace(
    expert_trace: dict[str, list[float]],
    gbm_trace: dict[str, list[float]],
    tuned_trace: dict[str, list[float]],
    output_path: Path,
) -> None:
    steps = np.arange(min(len(expert_trace["action"]), len(gbm_trace["action"]), len(tuned_trace["action"])))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, expert_trace["action"][: len(steps)], label="Expert PPO", color="#1D3557")
    ax.plot(steps, gbm_trace["action"][: len(steps)], label="GBM", color="#2A9D8F")
    ax.plot(steps, tuned_trace["action"][: len(steps)], label="Tuned GBM", color="#E76F51")
    ax.set_title("Torque Over Time (Single Episode)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Torque action")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate walkthrough plots for explainable RL distillation.")
    parser.add_argument("--env-id", default="Pendulum-v1")
    parser.add_argument("--timesteps", type=int, default=5_000)
    parser.add_argument("--samples", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--artifact-dir", default="artifacts/walkthrough")
    parser.add_argument("--ebm", action="store_true", help="Also train EBM and save its PDP plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # Keep train/collect deterministic for reproducibility.
    np.random.seed(42)

    _ = make_vec_env(args.env_id)
    expert = train_expert(args.env_id, total_timesteps=args.timesteps)
    x, y = collect_dataset(expert, env_id=args.env_id, n_samples=args.samples)

    gbm = train_gbm(x, y)
    export_gbm_trees(gbm, artifact_dir)

    if args.ebm:
        maybe_train_ebm(x, y, enabled=True, artifact_dir=artifact_dir)

    plot_feature_importance(gbm, artifact_dir / "feature_importance.png")
    plot_action_parity(expert, gbm, x, artifact_dir / "action_parity.png")

    sweep_values = np.linspace(-1.0, 2.0, 13)
    tuning_df = sweep_velocity_damping(
        gbm=gbm,
        env_id=args.env_id,
        values=sweep_values,
        episodes=args.eval_episodes,
    )
    tuning_df.to_csv(artifact_dir / "tuning_sweep.csv", index=False)
    plot_tuning_sweep(tuning_df, artifact_dir / "tuning_sweep.png")

    best_row = tuning_df.loc[tuning_df["mean_reward"].idxmax()]
    tuned = TunableGBMController(gbm=gbm, vel_damping=float(best_row["vel_damping"]))

    scores = {
        "Expert PPO": float(rollout(expert, args.env_id, n_episodes=args.eval_episodes)),
        "GBM": float(rollout(gbm, args.env_id, n_episodes=args.eval_episodes)),
        "Tuned GBM": float(rollout(tuned, args.env_id, n_episodes=args.eval_episodes)),
    }
    plot_reward_comparison(scores, artifact_dir / "reward_comparison.png")

    expert_trace = evaluate_episode_trace(expert, args.env_id)
    gbm_trace = evaluate_episode_trace(gbm, args.env_id)
    tuned_trace = evaluate_episode_trace(tuned, args.env_id)
    plot_torque_trace(expert_trace, gbm_trace, tuned_trace, artifact_dir / "torque_trace.png")

    summary = {
        "best_vel_damping": float(best_row["vel_damping"]),
        "best_sweep_reward": float(best_row["mean_reward"]),
        "scores": scores,
        "artifacts": {
            "trees_csv": str((artifact_dir / "gbm_trees.csv").resolve()),
            "feature_importance": str((artifact_dir / "feature_importance.png").resolve()),
            "action_parity": str((artifact_dir / "action_parity.png").resolve()),
            "tuning_sweep": str((artifact_dir / "tuning_sweep.png").resolve()),
            "reward_comparison": str((artifact_dir / "reward_comparison.png").resolve()),
            "torque_trace": str((artifact_dir / "torque_trace.png").resolve()),
            "sweep_csv": str((artifact_dir / "tuning_sweep.csv").resolve()),
        },
    }

    with (artifact_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Saved walkthrough artifacts to:", artifact_dir.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
