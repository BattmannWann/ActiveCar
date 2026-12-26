import argparse 
from datetime import datetime
import os 
from pathlib import Path 
from typing import Any, Dict, Optional 

import numpy as np 
from omegaconf import OmegaConf

from stable_baselines3 import PPO, SAC, TD3 
from stable_baselines3.common.callbacks import CheckpointCallback 
from stable_baselines3.common.monitor import Monitor 
from stable_baselines3.common.noise import NormalActionNoise 

from gym_implementation.ac_active_vis_gymnasium import AssettoCorsaGymnasiumWrapper


ALGO_REGISTRY = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3
}

OFF_POLICY_ALGO = {"sac", "td3"}


def parse_args():

    parser = argparse.ArgumentParser(description = "Train ActiveCar foveated vision agent with StableBaselines3 (PPO/SAC/TD3)")

    parser.add_argument("--config", type = str, default = "src/config_test.yaml", help = "Path to base YAML configuration file; relative paths are fine")
    parser.add_argument("--load-path", type = str, default = None, help = "Optional SB3 checkpoint .zip path to resume training from.")

    parser.add_argument("--mock", action = "store_true", help = "Use a lightweight mock AC environment for CPU 'smoke testing' (i.e., 'I want to check that things are working, but I don't want to do testing as I, like a sane person, want to use a GPU for that)")
    parser.add_argument("overrides", nargs = "*", help = "OmegaConf dotlist overrides (i.e., directly edit the config, YAML, file from the CLI; e.g., algo=ppo seed=123)")

    return parser.parse_args()


def _build_mock_env():

    """
    Lightweight mock matching the AssettoCorsaActiveVisionEnv for laptop smoke tests
    """

    class _MockLegacySpace: 

        def __init__(self, low, high, shape):

            self.low = np.full(shape, low, dtype = np.float32)
            self.high = np.full(shape, high, dtype = np.float32)
            self.shape = shape


    class _MockACEnv:

        def __init__(self):

            self.observation_space = _MockLegacySpace(-10.0, 10.0, (514, ))
            self.action_space = _MockLegacySpace(-1.0, 1.0, (3, ))

            self._max_episode_steps = 100
            self._t = 0

            self._last_action = np.zeros(3, dtype = np.float32)
            self._rng = np.random.default_rng(0)


        def seed(self, seed = None):
            self._rng = np.random.default_rng(seed)


        def reset(self):

            self._t = 0
            return np.zeros(514, dtype = np.float32)


        def set_actions(self, action):
            self._last_action = action


        def step(self):

            self._t += 1 
            obs = np.clip(self._rng.standard_normal(514).astype(np.float32), -10.0, 10.0)

            reward = float(np.clip(self._last_action[1], -1.0, 1.0))
            done = self._t >= self._max_episode_steps

            return obs, reward, done, {"speed": 25.0}


    return _MockACEnv()



def build_env(config: Any, use_mock: bool = False):

    if use_mock:
        legacy_env = _build_mock_env()

    else:

        from gym_implementation.ac_active_vis_env import AssettoCorsaActiveVisionEnv
        from visual_processing.fixation_locator import build_saliency_engine

        sal_cfg = config.Vision.saliency
        sal_params = OmegaConf.to_container(sal_cfg.params, resolve = True) if "params" in sal_cfg else {}

        saliency_engine = build_saliency_engine(sal_cfg.name, params = sal_params)

        legacy_env = AssettoCorsaActiveVisionEnv(
            config = config.AssettoCorsa,
            crop_size = int(config.get("crop_size", 96)),
            send_reset_on_start = True,
            visual_refresh_ms = float(config.get("visual_refresh_ms", 100.0)),
            saliency_engine = saliency_engine
        )

    wrapped = AssettoCorsaGymnasiumWrapper(legacy_env)
    return Monitor(wrapped)



def build_algo_kwargs(algo_name: str, env, config: Any, tb_dir: str) -> Dict[str, Any]:

    """
    Assemble sensible defaults per algorithm, overridable visa config.SB3.<algo>
    """

    common = {
        "policy": "MlpPolicy",
        "env": env,
        "seed": int(config.get("seed", 0)),
        "device": "auto", #autodetects if CUDA is available, if not, defaults to CPU
        "tensorboard_log": tb_dir,
        "verbose": 1,
    }

    if algo_name == "ppo":

        defaults = {
            "n_steps": 2048, 
            "batch_size": 64, 
            "n_epochs": 10, 
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95, 
            "clip_range": 0.2
        }

    elif algo_name == "sac":

        defaults = {
            "buffer_size": 300_000,
            "learning_starts": 5_000,
            "batch_size": 128,
            "learning_rate": 3e-4,
            "gamma": 0.992,
            "tau": 0.005,
        }

    elif algo_name == "td3":

        n_actions = env.action_space.shape[-1]

        defaults = {
            "buffer_size": 300_000,
            "learning_starts": 5_000,
            "batch_size": 128,
            "learning_rate": 1e-3,
            "gamma": 0.992,
            "tau": 0.005,
            "action_noise": NormalActionNoise(mean = np.zeros(n_actions), sigma = 0.1 * np.ones(n_actions)), 
        }

    else:
        raise ValueError(f"Unsupported algorithm '{algo_name}. Please choose from: {list(ALGO_REGISTRY)}")


    #Allow YAML/CLI overrides under SB3.<algo>
    sb3_cfg = config.get("SB3", {})
    algo_overrides = sb3_cfg.get(algo_name, {}) if sb3_cfg else {}

    if algo_overrides:
        defaults.update(OmegaConf.to_container(algo_overrides, resolve = True))


    return {**common, **defaults}


def main():

    args = parse_args()

    #Load the base configuration if present, otherwise begin empty
    base_cfg = OmegaConf.load(args.config) if Path(args.config).exists() else OmegaConf.create()

    cli_cfg = OmegaConf.from_dotlist(args.overrides)
    config = OmegaConf.merge(base_cfg, cli_cfg)

    algo_name = str(config.get("algo", "sac")).lower().strip()

    if algo_name not in ALGO_REGISTRY:
        raise ValueError(f"Unknown algorithm '{algo_name}'. Please choose from: {sorted(ALGO_REGISTRY)}")

    algo_cls = ALGO_REGISTRY[algo_name]
    total_timesteps = int(config.get("total_timesteps", 200_000))

    checkpoint_freq = int(config.get("checkpoint_freq", 25_000))
    seed = int(config.get("seed", 0))

    #Build the output dir
    sal_name = config.get("Vision", {}).get("saliency", {}).get("name", "mock") if not args.mock else "mock"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    work_dir = Path(f"data/outputs/sb3_{algo_name}_{sal_name}_seed_{seed}_{timestamp}")
    checkpoint_dir = work_dir / "checkpoints"

    tb_dir = work_dir / "tb_logs"
    checkpoint_dir.mkdir(parents = True, exist_ok = True)

    tb_dir.mkdir(parents = True, exist_ok = True)

    #Save resolved config for reproducibility
    OmegaConf.save(config, work_dir / "config_resolved.yaml")
    env = build_env(config, use_mock = args.mock)

    if args.load_path:

        print(f"[INFO] Resuming training of {algo_name.upper()} from: {args.load_path}")
        model = algo_cls.load(args.load_path, env = env, device = "auto", tensorboard_log = str(tb_dir))

        if algo_name in OFF_POLICY_ALGO:
            buf_path = Path(args.load_path).with_name("replay_buffer.pkl")

            if buf_path.exists():

                model.load_replay_buffer(str(buf_path))
                print(f"[INFO] Loaded replay buffer from: {buf_path}")

            else:
                print(f"[WARN] No replay_buffer.pkl found next to {args.load_path}; initialising with an empty buffer")

        reset_num_timesteps = False

    else:

        kwargs = build_algo_kwargs(algo_name, env, config, str(tb_dir))
        model = algo_cls(**kwargs)
        reset_num_timesteps = True


    #Periodic checkpoints keep save_replay_buffer=False to avoid filling the disk
    checkpoint_callback = CheckpointCallback(
        save_freq = checkpoint_freq,
        save_path = str(checkpoint_dir), 
        name_prefix = f"{algo_name}_model",
        save_replay_buffer = False,
        save_vecnormalize = False,
    )

    print(f"[INFO] Training {algo_name.upper()} | device = {model.device} | steps = {total_timesteps: ,} | out = {work_dir}")

    try: 
        model.learn(
            total_timesteps = total_timesteps,
            callback = checkpoint_callback, 
            reset_num_timesteps = reset_num_timesteps,
            progress_bar = True,
        )

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user; saving final model before exit...")

    finally:

        final_model_path = work_dir / f"{algo_name}_final"
        model.save(str(final_model_path))
        print(f"[SAVED] Final model -> {final_model_path}.zip")

        if algo_name in OFF_POLICY_ALGO:

            buf_save_path = work_dir / "replay_buffer.pkl"
            model.save_replay_buffer(str(buf_save_path))

            print(f"[SAVED] Replay buffer -> {buf_save_path}")

        env.close()


if __name__ == "__main__":
    main()
    



