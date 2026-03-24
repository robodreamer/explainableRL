import argparse
import warnings
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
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


def make_vec_env(env_id: str) -> DummyVecEnv:
    return DummyVecEnv([lambda: gym.make(env_id, render_mode=None)])


def train_expert(env_id: str, total_timesteps: int) -> PPO:
    print("Training expert PPO policy...")
    env = make_vec_env(env_id)
    model = PPO("MlpPolicy", env, verbose=0, device="cpu")
    model.learn(total_timesteps=total_timesteps)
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

    x = np.array(obs_list)
    y = np.array(act_list)

    print(
        f"Dataset collected: {x.shape[0]} samples | obs_dim={x.shape[1]} | act_dim={y.shape[1]}"
    )
    return x, y


def train_gbm(x: np.ndarray, y: np.ndarray) -> LGBMRegressor:
    if y.shape[1] != 1:
        raise ValueError(
            "This minimal example currently supports 1D action spaces only. "
            "Use one regressor per action dimension for multi-dim actions."
        )

    print("\nTraining GBM surrogate (interpretable tree ensemble)...")
    gbm = LGBMRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        verbosity=-1,
    )
    gbm.fit(x, y.ravel())

    importances = gbm.feature_importances_
    print("Feature importances:", importances)
    return gbm


def export_gbm_trees(gbm: LGBMRegressor, artifact_dir: Path) -> Path | None:
    booster = getattr(gbm, "booster_", None)
    if booster is None:
        print("Skipping GBM tree export: booster not available.")
        return None

    artifact_dir.mkdir(parents=True, exist_ok=True)
    trees_df = booster.trees_to_dataframe()
    output_path = artifact_dir / "gbm_trees.csv"
    trees_df.to_csv(output_path, index=False)
    print(f"Exported GBM trees: {output_path}")
    return output_path


def maybe_train_ebm(x: np.ndarray, y: np.ndarray, enabled: bool, artifact_dir: Path):
    if not enabled:
        print("\nSkipping EBM surrogate (disabled).")
        return None

    if y.shape[1] != 1:
        print("\nSkipping EBM surrogate: this minimal example supports only 1D actions.")
        return None

    try:
        from interpret.glassbox import ExplainableBoostingRegressor
    except Exception as exc:
        print(f"\nSkipping EBM surrogate: unable to import interpret ({exc}).")
        return None

    print("\nTraining EBM surrogate (Explainable Boosting Machine)...")
    ebm = ExplainableBoostingRegressor(random_state=42)
    ebm.fit(x, y.ravel())

    print("Saving EBM partial-dependence plots...")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    try:
        global_exp = ebm.explain_global(name="EBM")
        n_features = int(x.shape[1])

        for i in range(n_features):
            data = global_exp.data(i)
            names = data.get("names") if isinstance(data, dict) else None
            scores = data.get("scores") if isinstance(data, dict) else None
            if names is None or scores is None:
                continue

            feature_name = f"x{i}"
            if isinstance(data, dict) and data.get("name"):
                feature_name = str(data["name"])

            x_vals = np.asarray(names)
            y_vals = np.asarray(scores)

            if x_vals.shape[0] == y_vals.shape[0] + 1 and np.issubdtype(x_vals.dtype, np.number):
                x_plot = 0.5 * (x_vals[:-1] + x_vals[1:])
            elif x_vals.shape[0] == y_vals.shape[0]:
                x_plot = x_vals
            else:
                x_plot = np.arange(y_vals.shape[0])

            fig, ax = plt.subplots(figsize=(6, 4))
            if np.issubdtype(np.asarray(x_plot).dtype, np.number):
                ax.plot(x_plot, y_vals)
            else:
                ax.bar(np.arange(y_vals.shape[0]), y_vals)

            ax.set_title(f"EBM partial dependence: {feature_name}")
            ax.set_xlabel(feature_name)
            ax.set_ylabel("Contribution")
            fig.tight_layout()

            safe_name = feature_name.replace("/", "_").replace(" ", "_")
            output_path = artifact_dir / f"ebm_pdp_{i}_{safe_name}.png"
            fig.savefig(output_path, dpi=150)
            plt.close(fig)

        print(f"Saved EBM PDP plots under: {artifact_dir}")
    except Exception as exc:
        print(f"Could not render EBM PDP plots automatically: {exc}")

    return ebm


def maybe_train_symbolic(x: np.ndarray, y: np.ndarray, enabled: bool, niterations: int):
    if not enabled:
        print("\nSkipping symbolic regression (disabled).")
        return None

    try:
        from pysr import PySRRegressor
    except Exception as exc:
        print(f"\nSkipping symbolic regression: unable to import PySR ({exc}).")
        return None

    print("\nRunning symbolic regression (PySR)...")
    symbolic = PySRRegressor(
        niterations=niterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["cos", "sin", "exp", "log"],
        maxsize=15,
        multithreading=True,
        random_state=42,
    )
    symbolic.fit(x, y.ravel())

    best = symbolic.get_best()
    if best is not None:
        print("Best symbolic equation found:")
        print(best.equation)
    return symbolic


def predict_action(
    controller,
    obs_row: np.ndarray,
    action_low: np.ndarray,
    action_high: np.ndarray,
) -> np.ndarray:
    if isinstance(controller, PPO):
        action, _ = controller.predict(obs_row.reshape(1, -1), deterministic=True)
        out = action.reshape(1, -1)
    elif isinstance(controller, LGBMRegressor):
        out = np.asarray(
            controller.predict(obs_row.reshape(1, -1), validate_features=False)
        ).reshape(1, -1)
    else:
        out = np.asarray(controller.predict(obs_row.reshape(1, -1))).reshape(1, -1)

    return np.clip(out, action_low.reshape(1, -1), action_high.reshape(1, -1))


def rollout(controller, env_id: str, n_episodes: int = 20) -> float:
    env = make_vec_env(env_id)
    action_space = env.action_space

    rewards = []
    for _ in range(n_episodes):
        obs = env.reset()
        dones = np.array([False])
        total_r = 0.0

        while not bool(dones[0]):
            action = predict_action(controller, obs[0], action_space.low, action_space.high)
            obs, reward, dones, _ = env.step(action)
            total_r += float(reward[0])

        rewards.append(total_r)

    return float(np.mean(rewards))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill PPO policy to interpretable surrogates.")
    parser.add_argument("--env-id", default="Pendulum-v1", help="Gymnasium environment id.")
    parser.add_argument("--timesteps", type=int, default=50_000, help="PPO training timesteps.")
    parser.add_argument("--samples", type=int, default=10_000, help="Distillation dataset size.")
    parser.add_argument("--episodes", type=int, default=20, help="Evaluation episodes per controller.")
    parser.add_argument(
        "--symbolic",
        action="store_true",
        help="Enable symbolic regression with PySR (requires optional dependency and Julia runtime).",
    )
    parser.add_argument("--symbolic-iters", type=int, default=30, help="PySR iteration budget.")
    parser.add_argument(
        "--ebm",
        action="store_true",
        help="Enable ExplainableBoostingRegressor surrogate and save PDP plots.",
    )
    parser.add_argument(
        "--export-gbm-trees",
        action="store_true",
        help="Export full GBM tree structure as CSV with trees_to_dataframe().",
    )
    parser.add_argument(
        "--artifact-dir",
        default="artifacts",
        help="Directory for tree exports and PDP plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = Path(args.artifact_dir)

    expert = train_expert(args.env_id, args.timesteps)
    x, y = collect_dataset(expert, args.env_id, args.samples)

    gbm = train_gbm(x, y)
    if args.export_gbm_trees:
        export_gbm_trees(gbm, artifact_dir)

    ebm = maybe_train_ebm(x, y, args.ebm, artifact_dir)
    symbolic = maybe_train_symbolic(x, y, args.symbolic, args.symbolic_iters)

    print("\nEvaluating controllers...")
    print(f"Original RL policy reward: {rollout(expert, args.env_id, args.episodes):.1f}")
    print(f"GBM surrogate reward:       {rollout(gbm, args.env_id, args.episodes):.1f}")

    if ebm is not None:
        print(f"EBM surrogate reward:       {rollout(ebm, args.env_id, args.episodes):.1f}")

    if symbolic is not None:
        print(f"Symbolic surrogate reward:  {rollout(symbolic, args.env_id, args.episodes):.1f}")


if __name__ == "__main__":
    main()
