import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from tqdm import tqdm

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
)
warnings.filterwarnings(
    "ignore",
    message="CUDA initialization: The NVIDIA driver on your system is too old",
)

@dataclass
class MultiActionGBMController:
    models: list[LGBMRegressor]
    global_gain: float = 1.0
    joint_gains: np.ndarray | None = None
    joint_bias: np.ndarray | None = None
    vel_damping: float = 0.0
    vel_obs_indices: list[int] | None = None

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x)
        preds = np.column_stack(
            [
                model.predict(x, validate_features=False)
                for model in self.models
            ]
        )

        act_dim = preds.shape[1]
        joint_gains = (
            np.ones(act_dim, dtype=np.float32)
            if self.joint_gains is None
            else np.asarray(self.joint_gains, dtype=np.float32)
        )
        joint_bias = (
            np.zeros(act_dim, dtype=np.float32)
            if self.joint_bias is None
            else np.asarray(self.joint_bias, dtype=np.float32)
        )

        tuned = self.global_gain * preds * joint_gains + joint_bias

        if self.vel_obs_indices:
            vel = x[:, self.vel_obs_indices]
            damping_term = self.vel_damping * np.mean(vel, axis=1, keepdims=True)
            tuned = tuned - damping_term

        return tuned


def make_vec_env(env_id: str) -> DummyVecEnv:
    return DummyVecEnv([lambda: gym.make(env_id, render_mode=None)])


def ensure_env_available(env_id: str) -> None:
    try:
        env = gym.make(env_id)
        env.close()
    except Exception as exc:
        raise RuntimeError(
            f"Could not create {env_id}. Install MuJoCo extras first: `uv sync --extra quadruped`\n"
            f"Original error: {exc}"
        ) from exc


def maybe_load_or_train_expert(
    env_id: str,
    timesteps: int,
    load_path: Path | None,
    save_path: Path | None,
) -> PPO:
    env = make_vec_env(env_id)

    if load_path is not None and (load_path.with_suffix(".zip")).exists():
        print(f"Loading expert policy from {load_path}.zip")
        return PPO.load(str(load_path), env=env, device="cpu")

    print("Training expert PPO policy for quadruped locomotion...")
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    model.learn(total_timesteps=timesteps)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        print(f"Saved expert policy to {save_path}.zip")

    return model


def collect_dataset(model: PPO, env_id: str, n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    print("Collecting dataset from expert policy...")
    env = make_vec_env(env_id)
    obs = env.reset()

    obs_list = []
    act_list = []

    for _ in tqdm(range(n_samples)):
        action, _ = model.predict(obs, deterministic=True)
        obs_list.append(obs[0].copy())
        act_list.append(action[0].copy())

        obs, _, dones, _ = env.step(action)
        if bool(dones[0]):
            obs = env.reset()

    x = np.asarray(obs_list)
    y = np.asarray(act_list)

    print(
        f"Dataset collected: {x.shape[0]} samples | obs_dim={x.shape[1]} | act_dim={y.shape[1]}"
    )
    return x, y


def train_gbm_ensemble(x: np.ndarray, y: np.ndarray) -> list[LGBMRegressor]:
    print("Training per-joint GBM surrogate ensemble...")

    models: list[LGBMRegressor] = []
    for joint in range(y.shape[1]):
        model = LGBMRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            random_state=42 + joint,
            verbosity=-1,
        )
        model.fit(x, y[:, joint])
        models.append(model)

    return models


def export_gbm_trees(models: list[LGBMRegressor], artifact_dir: Path) -> list[Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    for joint, model in enumerate(models):
        booster = getattr(model, "booster_", None)
        if booster is None:
            continue

        df = booster.trees_to_dataframe()
        path = artifact_dir / f"gbm_action_{joint}_trees.csv"
        df.to_csv(path, index=False)
        paths.append(path)

    print(f"Exported {len(paths)} GBM tree tables.")
    return paths


def predict_actions(controller, x: np.ndarray) -> np.ndarray:
    if isinstance(controller, PPO):
        actions, _ = controller.predict(x, deterministic=True)
        return np.asarray(actions)

    return np.asarray(controller.predict(x))


def rollout(controller, env_id: str, n_episodes: int) -> float:
    env = make_vec_env(env_id)
    action_space = env.action_space

    rewards = []
    for _ in range(n_episodes):
        obs = env.reset()
        dones = np.array([False])
        total_r = 0.0

        while not bool(dones[0]):
            if isinstance(controller, PPO):
                action, _ = controller.predict(obs, deterministic=True)
            else:
                action = np.asarray(controller.predict(obs)).reshape(1, -1)

            action = np.clip(action, action_space.low.reshape(1, -1), action_space.high.reshape(1, -1))
            obs, reward, dones, _ = env.step(action)
            total_r += float(reward[0])

        rewards.append(total_r)

    return float(np.mean(rewards))


def plot_feature_heatmap(models: list[LGBMRegressor], output_path: Path, max_features: int = 24) -> None:
    importances = np.vstack([m.feature_importances_ for m in models])
    shown = min(max_features, importances.shape[1])
    mat = importances[:, :shown]

    fig, ax = plt.subplots(figsize=(10, 4))
    img = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap="viridis")
    ax.set_title("GBM Feature Importance Heatmap (actions x observations)")
    ax.set_xlabel("Observation index")
    ax.set_ylabel("Action index")
    fig.colorbar(img, ax=ax, shrink=0.9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_action_parity_joint0(expert: PPO, controller, x: np.ndarray, output_path: Path) -> None:
    sample = min(2000, x.shape[0])
    idx = np.linspace(0, x.shape[0] - 1, sample).astype(int)
    x_sample = x[idx]

    expert_actions = predict_actions(expert, x_sample)
    model_actions = predict_actions(controller, x_sample)

    e0 = expert_actions[:, 0]
    m0 = model_actions[:, 0]

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(e0, m0, s=8, alpha=0.35, color="#457B9D")

    low = float(min(e0.min(), m0.min()))
    high = float(max(e0.max(), m0.max()))
    ax.plot([low, high], [low, high], "--", color="#E63946", linewidth=1)

    ax.set_title("Action parity (joint 0): Expert vs Distilled")
    ax.set_xlabel("Expert action")
    ax.set_ylabel("Distilled action")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def sweep_global_gain(
    models: list[LGBMRegressor],
    env_id: str,
    gains: np.ndarray,
    n_episodes: int,
    vel_obs_indices: list[int] | None,
) -> pd.DataFrame:
    rows = []

    for gain in gains:
        controller = MultiActionGBMController(
            models=models,
            global_gain=float(gain),
            vel_damping=0.0,
            vel_obs_indices=vel_obs_indices,
        )
        reward = rollout(controller, env_id=env_id, n_episodes=n_episodes)
        rows.append({"global_gain": float(gain), "mean_reward": float(reward)})

    return pd.DataFrame(rows)


def plot_gain_sweep(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["global_gain"], df["mean_reward"], marker="o", color="#264653")

    best = df.loc[df["mean_reward"].idxmax()]
    ax.scatter([best["global_gain"]], [best["mean_reward"]], color="#E63946", s=50)
    ax.set_title("Quadruped tuning sweep: global action gain")
    ax.set_xlabel("global_gain")
    ax.set_ylabel("Mean episode reward")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_reward_comparison(scores: dict[str, float], output_path: Path) -> None:
    labels = list(scores.keys())
    values = [scores[k] for k in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=["#577590", "#43AA8B", "#F3722C"][: len(labels)])
    ax.set_title("Quadruped controller reward comparison")
    ax.set_ylabel("Mean episode reward")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quadruped Ant-v5 explainable distillation experiment")
    parser.add_argument("--env-id", default="Ant-v5")
    parser.add_argument("--timesteps", type=int, default=80_000)
    parser.add_argument("--samples", type=int, default=8_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--artifact-dir", default="artifacts/quadruped_ant")
    parser.add_argument("--gain-min", type=float, default=0.6)
    parser.add_argument("--gain-max", type=float, default=1.4)
    parser.add_argument("--gain-steps", type=int, default=9)
    parser.add_argument(
        "--load-expert-path",
        default="",
        help="Path prefix for PPO zip to load (without .zip).",
    )
    parser.add_argument(
        "--save-expert-path",
        default="",
        help="Path prefix for PPO zip to save (without .zip).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    ensure_env_available(args.env_id)

    load_path = Path(args.load_expert_path) if args.load_expert_path else None
    save_path = Path(args.save_expert_path) if args.save_expert_path else artifact_dir / "expert_ppo_ant"

    expert = maybe_load_or_train_expert(
        env_id=args.env_id,
        timesteps=args.timesteps,
        load_path=load_path,
        save_path=save_path,
    )

    x, y = collect_dataset(expert, env_id=args.env_id, n_samples=args.samples)

    models = train_gbm_ensemble(x, y)
    tree_paths = export_gbm_trees(models, artifact_dir)

    base_controller = MultiActionGBMController(models=models)

    plot_feature_heatmap(models, artifact_dir / "feature_heatmap.png")
    plot_action_parity_joint0(expert, base_controller, x, artifact_dir / "action_parity_joint0.png")

    # Heuristic: Ant observation often stores body/joint velocities in the tail.
    vel_obs_indices = list(range(max(0, x.shape[1] - 8), x.shape[1]))

    gains = np.linspace(args.gain_min, args.gain_max, args.gain_steps)
    sweep_df = sweep_global_gain(
        models=models,
        env_id=args.env_id,
        gains=gains,
        n_episodes=args.eval_episodes,
        vel_obs_indices=vel_obs_indices,
    )
    sweep_df.to_csv(artifact_dir / "gain_sweep.csv", index=False)
    plot_gain_sweep(sweep_df, artifact_dir / "gain_sweep.png")

    best_row = sweep_df.loc[sweep_df["mean_reward"].idxmax()]
    tuned = MultiActionGBMController(
        models=models,
        global_gain=float(best_row["global_gain"]),
        vel_damping=0.0,
        vel_obs_indices=vel_obs_indices,
    )

    scores = {
        "Expert PPO": float(rollout(expert, args.env_id, n_episodes=args.eval_episodes)),
        "GBM ensemble": float(rollout(base_controller, args.env_id, n_episodes=args.eval_episodes)),
        "Tuned GBM": float(rollout(tuned, args.env_id, n_episodes=args.eval_episodes)),
    }
    plot_reward_comparison(scores, artifact_dir / "reward_comparison.png")

    summary = {
        "env_id": args.env_id,
        "obs_dim": int(x.shape[1]),
        "act_dim": int(y.shape[1]),
        "best_global_gain": float(best_row["global_gain"]),
        "best_gain_reward": float(best_row["mean_reward"]),
        "scores": scores,
        "tree_exports": [str(path.resolve()) for path in tree_paths],
        "artifacts": {
            "feature_heatmap": str((artifact_dir / "feature_heatmap.png").resolve()),
            "action_parity_joint0": str((artifact_dir / "action_parity_joint0.png").resolve()),
            "gain_sweep_csv": str((artifact_dir / "gain_sweep.csv").resolve()),
            "gain_sweep_plot": str((artifact_dir / "gain_sweep.png").resolve()),
            "reward_comparison": str((artifact_dir / "reward_comparison.png").resolve()),
        },
    }

    with (artifact_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
