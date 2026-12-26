import argparse
from pathlib import Path
from typing import Any, List, Optional

import numpy as np
from omegaconf import OmegaConf

from train_sb3 import ALGO_REGISTRY, build_env


def parse_args():

    parser = argparse.ArgumentParser(description="Evaluate a saved Stable-Baselines3 checkpoint (PPO/SAC/TD3) deterministically.")

    parser.add_argument(
        "--load_path",
        type=str,
        required=True,
        help="Path to the saved SB3 checkpoint .zip file (with or without .zip).",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="src/config_test.yaml",
        help="Path to base YAML config (or the run's config_resolved.yaml).",
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of deterministic evaluation episodes to run.",
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional safety cap on steps per episode.",
    )

    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic actions instead of deterministic=True.",
    )

    parser.add_argument(
        "--mock",
        action="store_true",
        help="Evaluate against the lightweight mock environment (no Assetto Corsa required).",
    )

    parser.add_argument(
        "overrides",
        nargs="*",
        help="OmegaConf dotlist overrides (e.g., algo=ppo Vision.saliency.name=dasrse seed=42).",
    )

    return parser.parse_args()


def infer_algo_name(load_path: str, config: Any) -> str:

    """
    Resolve algorithm from config override, or infer from checkpoint filename prefix.
    """

    if config.get("algo"):
        return str(config.algo).lower().strip()

    stem = Path(load_path).name.lower()

    for name in ALGO_REGISTRY:
        if stem.startswith(name):
            return name

    raise ValueError(f"Could not infer algorithm from '{load_path}'. Pass algo=ppo|sac|td3 explicitly.")


def evaluate_model(
    model: Any,
    env: Any,
    num_episodes: int,
    deterministic: bool = True,
    max_steps: Optional[int] = None,
    seed: int = 0,
) -> None:
    
    ep_rewards: List[float] = []
    ep_lengths: List[int] = []
    ep_mean_speeds_kmh: List[float] = []

    for ep in range(1, num_episodes + 1):

        obs, _ = env.reset(seed=seed + ep - 1)
        done = False
        ep_reward = 0.0
        steps = 0
        speeds_kmh: List[float] = []

        while not done:

            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)

            ep_reward += float(reward)
            steps += 1
            done = bool(terminated or truncated)

            # Extract speed (m/s -> km/h) from either live AC telemetry or mock info
            if isinstance(info, dict):

                if "telemetry" in info and isinstance(info["telemetry"], dict) and "speed" in info["telemetry"]:
                    speeds_kmh.append(float(info["telemetry"]["speed"]) * 3.6)
                
                elif "speed" in info:
                    speeds_kmh.append(float(info["speed"]) * 3.6)

            if max_steps is not None and steps >= max_steps:
                break

        mean_speed = float(np.mean(speeds_kmh)) if speeds_kmh else float("nan")
        ep_rewards.append(ep_reward)
        ep_lengths.append(steps)

        if speeds_kmh:
            ep_mean_speeds_kmh.append(mean_speed)

        speed_str = f"{mean_speed:.1f} km/h" if speeds_kmh else "n/a"
        
        print(
            f"[EP {ep}/{num_episodes}] Reward: {ep_reward:8.2f} | "
            f"Steps: {steps:5d} | Mean Speed: {speed_str}"
        )

    print("-" * 60)
    
    print(
        f"Summary ({num_episodes} eps, deterministic={deterministic}) | "
        f"Mean Reward: {np.mean(ep_rewards):.2f} ± {np.std(ep_rewards):.2f} | "
        f"Mean Steps: {np.mean(ep_lengths):.1f}"
    )

    if ep_mean_speeds_kmh:
        print(f"Mean Speed: {np.mean(ep_mean_speeds_kmh):.1f} ± {np.std(ep_mean_speeds_kmh):.1f} km/h")


def main():
    args = parse_args()

    # Auto-prefer the run's saved config_resolved.yaml if present alongside the checkpoint
    load_path = Path(args.load_path)
    auto_cfg = load_path.parent / "config_resolved.yaml"
    cfg_path = auto_cfg if (args.config == "src/config_test.yaml" and auto_cfg.exists()) else Path(args.config)

    base_cfg = OmegaConf.load(cfg_path) if cfg_path.exists() else OmegaConf.create()
    cli_cfg = OmegaConf.from_dotlist(args.overrides)
    config = OmegaConf.merge(base_cfg, cli_cfg)

    algo_name = infer_algo_name(args.load_path, config)

    if algo_name not in ALGO_REGISTRY:
        raise ValueError(f"Unknown algo '{algo_name}'. Choose from: {sorted(ALGO_REGISTRY)}")

    seed = int(config.get("seed", 0))
    env = build_env(config, use_mock=args.mock)

    try:
        
        print(f"[INFO] Loading {algo_name.upper()} checkpoint: {args.load_path}")
        print(f"[INFO] Config source: {cfg_path if cfg_path.exists() else 'CLI/defaults only'}")
        
        model = ALGO_REGISTRY[algo_name].load(args.load_path, env=env, device="auto")
        print(f"[INFO] Loaded on device={model.device}")

        evaluate_model(
            model=model,
            env=env,
            num_episodes=args.episodes,
            deterministic=not args.stochastic,
            max_steps=args.max_steps,
            seed=seed,
        )

    except KeyboardInterrupt:
        print("\n[INFO] Evaluation interrupted by user.")
    
    finally:
        env.close()


if __name__ == "__main__":
    main()