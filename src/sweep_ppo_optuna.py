import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
from omegaconf import OmegaConf

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from train_sb3 import build_env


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

        # SB3 wraps single envs in DummyVecEnv -> Monitor -> AssettoCorsaGymnasiumWrapper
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

        self.trial.report(mean_reward, step = self.num_timesteps)

        if self.trial.should_prune():

            self.is_pruned = True
            return False

        return True


def parse_args():

    parser = argparse.ArgumentParser(description = "Run a resumable Optuna hyperparameter sweep for PPO on ActiveCar.")

    parser.add_argument(
        "--config",
        type = str,
        default = "src/config_test.yaml",
        help = "Path to base YAML config.",
    )

    parser.add_argument(
        "--study_name",
        type = str,
        default = "activecar_ppo_sweep",
        help = "Optuna study name.",
    )

    parser.add_argument(
        "--storage",
        type = str,
        default = "sqlite:///data/outputs/ppo_optuna_study.db",
        help = "Optuna SQLite storage URL for pause/resume persistence.",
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


def sample_ppo_params(trial: optuna.Trial, mock: bool = False) -> Dict[str, Any]:
    
    """
    Compact PPO search space tailored to a single real-time simulator.
    """

    if mock:
        
        n_steps = trial.suggest_categorical("n_steps", [64, 128])
        batch_size = trial.suggest_categorical("batch_size", [32, 64])
    
    else:
        
        n_steps = trial.suggest_categorical("n_steps", [1024, 2048, 4096])
        batch_size = trial.suggest_categorical("batch_size", [64, 128])

    return {
        "learning_rate": trial.suggest_float("learning_rate", 5e-5, 5e-4, log=True),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "gamma": trial.suggest_categorical("gamma", [0.99, 0.992, 0.995]),
        "ent_coef": trial.suggest_float("ent_coef", 1e-4, 1e-2, log=True),
        "clip_range": trial.suggest_categorical("clip_range", [0.1, 0.2, 0.3]),
        "gae_lambda": 0.95,
        "n_epochs": 10,
    }


def main():

    args = parse_args()

    # Ensure SQLite parent directory exists if using a local file DB
    if args.storage.startswith("sqlite:///"):
        
        db_path = Path(args.storage.replace("sqlite:///", ""))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    base_cfg = OmegaConf.load(args.config) if Path(args.config).exists() else OmegaConf.create()
    cli_cfg = OmegaConf.from_dotlist(args.overrides)
    
    config = OmegaConf.merge(base_cfg, cli_cfg)
    base_seed = int(config.get("seed", 0))

    run_dir = Path(f"data/outputs/optuna_{args.study_name}")
    run_dir.mkdir(parents=True, exist_ok=True)

    sampler = TPESampler(seed=base_seed)
    
    pruner = MedianPruner(
        n_startup_trials = 3,
        n_warmup_steps = max(args.trial_timesteps // 3, args.report_freq),
        interval_steps = args.report_freq,
    )

    study = optuna.create_study(
        study_name = args.study_name,
        storage = args.storage,
        direction = "maximize",
        sampler = sampler,
        pruner = pruner,
        load_if_exists = True,
    )


    def objective(trial: optuna.Trial) -> float:

        params = sample_ppo_params(trial, mock=args.mock)
        trial_seed = base_seed + trial.number
        
        tb_dir = run_dir / "tb_logs" / f"trial_{trial.number:03d}"
        tb_dir.mkdir(parents = True, exist_ok = True)

        env = build_env(config, use_mock = args.mock)

        callback = MonitorPruningCallback(
            trial = trial,
            report_freq = args.report_freq,
            window_size = 10,
        )

        try:
            
            model = PPO(
                policy = "MlpPolicy",
                env = env,
                seed = trial_seed,
                device = "auto",
                tensorboard_log = str(tb_dir),
                verbose = 0,
                **params,
            )

            model.learn(
                total_timesteps = args.trial_timesteps,
                callback = callback,
                progress_bar = False,
            )

            if callback.is_pruned:
                raise optuna.exceptions.TrialPruned()

            # Score by mean of the last 10 completed episodes
            rewards = env.get_episode_rewards()

            if not rewards:
                return float("-inf")
            
            final_score = float(np.mean(rewards[-10:]))

            # Save model checkpoint for completed trials
            model_path = run_dir / f"trial_{trial.number:03d}_ppo"
            model.save(str(model_path))

            return final_score

        finally:
            env.close()

    print(
        f"[INFO] Starting Optuna study '{args.study_name}' | storage = {args.storage} | "
        f"trials = {args.n_trials} | steps/trial = {args.trial_timesteps:,}"
    )

    try:
        study.optimize(objective, n_trials = args.n_trials)

    except KeyboardInterrupt:
        print("\n[INFO] Sweep interrupted; completed trials are saved in SQLite.")

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    
    if completed:

        best = study.best_trial
        print("-" * 60)
        
        print(f"[BEST] Trial #{best.number} | Score: {best.value:.2f}")
        print(f"[BEST] Params: {best.params}")

        best_cfg_path = run_dir / f"best_ppo_params_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        OmegaConf.save(OmegaConf.create({"SB3": {"ppo": best.params}}), best_cfg_path)
        
        print(f"[SAVED] Best params YAML -> {best_cfg_path}")

    else:
        print("[INFO] No completed trials yet.")


if __name__ == "__main__":
    main()