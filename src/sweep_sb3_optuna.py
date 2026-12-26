import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from omegaconf import OmegaConf
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise

from train_sb3 import ALGO_REGISTRY, build_env


class MonitorPruningCallback(BaseCallback):

    """
    Reports rolling mean episode reward from SB3's Monitor wrapper to Optuna
    and prunes weak trials early without creating a second evaluation environment.
    """

    def __init__(
        self,
        trial: optuna.Trial,
        report_freq: int = 10_000,
        window_size: int = 10,
        verbose: int = 0,
    ):
        
        super().__init__(verbose)
        self.trial = trial
        self.report_freq = report_freq
        self.window_size = window_size
        self.is_pruned = False
        self._last_report_step = 0


    def _get_recent_mean_reward(self) -> float | None:

        if hasattr(self.training_env, "envs") and len(self.training_env.envs) > 0:
            env = self.training_env.envs[0]

            if hasattr(env, "get_episode_rewards"):
                rewards = env.get_episode_rewards()

                if rewards:
                    return float(np.mean(rewards[-self.window_size :]))
        
        return None


    def _on_step(self) -> bool:

        if (self.num_timesteps - self._last_report_step) < self.report_freq:
            return True

        self._last_report_step = self.num_timesteps
        mean_reward = self._get_recent_mean_reward()

        if mean_reward is None:
            return True

        self.trial.report(mean_reward, step=self.num_timesteps)

        if self.trial.should_prune():
            
            self.is_pruned = True
            return False

        return True


def parse_args():

    parser = argparse.ArgumentParser(description="Run a resumable Optuna hyperparameter sweep for SB3 (PPO/SAC/TD3) on ActiveCar.")

    parser.add_argument(
        "--algo",
        type = str,
        required = True,
        choices = sorted(ALGO_REGISTRY.keys()),
        help = "Algorithm to sweep (ppo, sac, or td3).",
    )

    parser.add_argument(
        "--config",
        type = str,
        default = "src/config_test.yaml",
        help = "Path to base YAML config.",
    )

    parser.add_argument(
        "--study_name",
        type = str,
        default = None,
        help = "Optuna study name (defaults to activecar_<algo>_sweep).",
    )

    parser.add_argument(
        "--storage",
        type = str,
        default = None,
        help = "Optuna SQLite storage URL (defaults to sqlite:///data/outputs/<algo>_optuna_study.db).",
    )

    parser.add_argument(
        "--n_trials",
        type = int,
        default = 12,
        help = "Number of Optuna trials to run in this session.",
    )

    parser.add_argument(
        "--trial_timesteps",
        type = int,
        default = 120_000,
        help = "Training timesteps per trial.",
    )

    parser.add_argument(
        "--report_freq",
        type = int,
        default = 20_000,
        help = "Steps between intermediate reward reports for pruning.",
    )

    parser.add_argument(
        "--mock",
        action = "store_true",
        help = "Use the lightweight mock environment for laptop CPU smoke testing.",
    )

    parser.add_argument(
        "overrides",
        nargs = "*",
        help = "OmegaConf dotlist overrides (e.g., Vision.saliency.name=dasrse seed=842193).",
    )

    return parser.parse_args()


def sample_algo_params(
    trial: optuna.Trial,
    algo_name: str,
    env: Any,
    mock: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    
    """
    Sample compact, simulator-friendly hyperparameters for the selected algorithm.
    Returns (model_kwargs, yaml_safe_params).
    """

    if algo_name == "ppo":

        n_steps = trial.suggest_categorical("n_steps", [64, 128] if mock else [1024, 2048, 4096])
        batch_size = trial.suggest_categorical("batch_size", [32, 64] if mock else [64, 128])
        
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True),
            "n_steps": n_steps,
            "batch_size": batch_size,
            "gamma": trial.suggest_categorical("gamma", [0.99, 0.992, 0.995]),
            "ent_coef": trial.suggest_float("ent_coef", 1e-4, 1e-2, log=True),
            "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
            "gae_lambda": 0.95,
            "n_epochs": 10,
        }

        return params, dict(params)

    if algo_name == "sac":

        params = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64] if mock else [64, 128, 256]),
            "gamma": trial.suggest_categorical("gamma", [0.99, 0.992, 0.995]),
            "tau": trial.suggest_categorical("tau", [0.005, 0.01, 0.02]),
            "buffer_size": 1_000 if mock else 300_000,
            "learning_starts": 64 if mock else 5_000,
        }
        return params, dict(params)

    if algo_name == "td3":

        n_actions = env.action_space.shape[-1]
        noise_sigma = trial.suggest_float("action_noise_sigma", 0.05, 0.25)
        
        shared = {
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64] if mock else [64, 128, 256]),
            "gamma": trial.suggest_categorical("gamma", [0.99, 0.992, 0.995]),
            "tau": trial.suggest_categorical("tau", [0.005, 0.01, 0.02]),
            "buffer_size": 1_000 if mock else 300_000,
            "learning_starts": 64 if mock else 5_000,
        }

        model_kwargs = {
            **shared,
            "action_noise": NormalActionNoise(mean=np.zeros(n_actions), sigma=noise_sigma * np.ones(n_actions), ),
        }

        yaml_params = {**shared, "action_noise_sigma": noise_sigma}
        return model_kwargs, yaml_params

    raise ValueError(f"Unsupported algo '{algo_name}'. Choose from: {sorted(ALGO_REGISTRY)}")


def main():

    args = parse_args()
    algo_name = args.algo.lower().strip()
    algo_cls = ALGO_REGISTRY[algo_name]

    study_name = args.study_name or f"activecar_{algo_name}_sweep"
    storage = args.storage or f"sqlite:///data/outputs/{algo_name}_optuna_study.db"

    if storage.startswith("sqlite:///"):
        db_path = Path(storage.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    base_cfg = OmegaConf.load(args.config) if Path(args.config).exists() else OmegaConf.create()
    cli_cfg = OmegaConf.from_dotlist(args.overrides)
    config = OmegaConf.merge(base_cfg, cli_cfg)
    base_seed = int(config.get("seed", 0))

    run_dir = Path(f"data/outputs/optuna_{study_name}")
    run_dir.mkdir(parents = True, exist_ok = True)

    sampler = TPESampler(seed = base_seed)

    pruner = MedianPruner(
        n_startup_trials = 3,
        n_warmup_steps = max(args.trial_timesteps // 3, args.report_freq),
        interval_steps = args.report_freq,
    )

    study = optuna.create_study(
        study_name = study_name,
        storage = storage,
        direction = "maximize",
        sampler = sampler,
        pruner = pruner,
        load_if_exists = True,
    )

    def objective(trial: optuna.Trial) -> float:

        trial_seed = base_seed + trial.number
        tb_dir = run_dir / "tb_logs" / f"trial_{trial.number:03d}"
        tb_dir.mkdir(parents = True, exist_ok = True)

        env = build_env(config, use_mock=args.mock)
        model_kwargs, _ = sample_algo_params(trial, algo_name, env, mock=args.mock)
        
        callback = MonitorPruningCallback(
            trial = trial,
            report_freq = args.report_freq,
            window_size = 10,
        )

        try:
            model = algo_cls(
                policy = "MlpPolicy",
                env = env,
                seed = trial_seed,
                device = "auto",
                tensorboard_log = str(tb_dir),
                verbose = 0,
                **model_kwargs,
            )

            model.learn(
                total_timesteps=args.trial_timesteps,
                callback=callback,
                progress_bar=False,
            )

            if callback.is_pruned:
                raise optuna.exceptions.TrialPruned()

            rewards = env.get_episode_rewards()

            if not rewards:
                return float("-inf")
            
            final_score = float(np.mean(rewards[-10:]))

            model_path = run_dir / f"trial_{trial.number:03d}_{algo_name}"
            model.save(str(model_path))
            
            return final_score
        
        finally:
            env.close()

    print(
        f"[INFO] Starting {algo_name.upper()} Optuna study '{study_name}' | "
        f"storage={storage} | trials={args.n_trials} | steps/trial={args.trial_timesteps:,}"
    )

    try:
        study.optimize(objective, n_trials=args.n_trials)

    except KeyboardInterrupt:
        print("\n[INFO] Sweep interrupted; completed trials are saved in SQLite.")

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if completed:
        
        best = study.best_trial
        print("-" * 60)
        
        print(f"[BEST] {algo_name.upper()} Trial #{best.number} | Score: {best.value:.2f}")
        print(f"[BEST] Params: {best.params}")

        best_cfg_path = run_dir / f"best_{algo_name}_params_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        OmegaConf.save(OmegaConf.create({"SB3": {algo_name: best.params}}), best_cfg_path)
        print(f"[SAVED] Best params YAML -> {best_cfg_path}")
    
    else:
        print("[INFO] No completed trials yet.")


if __name__ == "__main__":
    main()