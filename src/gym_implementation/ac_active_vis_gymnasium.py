from typing import Any, Dict, Optional, Tuple 

import gymnasium as gym 
from gymnasium import spaces 
import numpy as np


class AssettoCorsaGymnasiumWrapper(gym.Env):

    """
    Thin Gymnasium wrapper around the legacy Gym AssettoCorsaActiveVisionEnv. 

    This will keep the DirectWindowGrabber in `screen_grabber/`, all saliency engines, and the FovealVisionEncoder untouched. 
    """

    metadata = {"render_modes": []}


    def __init__(self, env: Any, max_episode_steps: Optional[int] = None):

        super().__init__()
        self._env = env

        self._max_episode_steps = max_episode_steps or getattr(env, "_max_episode_steps", None)
        self._episode_steps = 0

        #Mirror observation and action spaces with gymnasium.spaces
        obs_space = env.observation_space #_MockLegacySpace(-10.0, 10.0, (514, ))
        act_space = env.action_space

        self.observation_space = spaces.Box(
            low = np.asarray(obs_space.low, dtype = np.float32),
            high = np.asarray(obs_space.high, dtype = np.float32), 
            shape = obs_space.shape, 
            dtype = np.float32
        ) 

        self.action_space = spaces.Box(
            low = np.asarray(act_space.low, dtype = np.float32), 
            high = np.asarray(act_space.high, dtype = np.float32), 
            shape = act_space.shape, 
            dtype = np.float32
        )


    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:

        super().reset(seed = seed)

        if seed is not None and hasattr(self._env, "seed"):
            self._env.seed(seed)

        self._episode_steps = 0
        obs = self._env.reset()

        if isinstance(obs, tuple):
            obs = obs[0]

        obs = np.asarray(obs, dtype = np.float32)
        return obs, {}


    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:

        action = np.asarray(action, dtype = np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        self._episode_steps += 1

        if hasattr(self._env, "set_actions"):

            self._env.set_actions(action)
            result = self._env.step()

        else:
            result = self._env.step(action)


        if len(result) == 5:

            next_obs, reward, terminated, truncated, info = result 
            terminated = bool(terminated)
            truncated = bool(truncated)

        else:

            next_obs, reward, done, info = result 
            info = dict(info) if info else {}

            hit_time_limit = (self._max_episode_steps is not None and self._episode_steps >= self._max_episode_steps)
            truncated = bool(info.get("TimeLimit.truncated", False) or hit_time_limit) 

            terminated = bool(done) and not truncated


        next_obs = np.asarray(next_obs, dtype = np.float32)
        reward = float(reward)

        info = dict(info) if info else {}
        return next_obs, reward, terminated, truncated, info


    def close(self) -> None:

        if hasattr(self._env, "close"):
            self._env.close()


    def __getattr__(self, name: str) -> Any:

        """
        Forward active vision inspection attrs (latest_crop, latest_gaze, etc...)
        """

        return getattr(self._env, name)




# === Testing without AC ===

if __name__ == "__main__":

    from stable_baselines3.common.env_checker import check_env

    class _MockLegacySpace:

        def __init__(self, low, high, shape):

            self.low = np.full(shape, low, dtype = np.float32)
            self.high = np.full(shape, high, dtype = np.float32)
            self.shape = shape 


    class _MockACEnv:

        def __init__(self):

            self.observation_shape = _MockLegacySpace(-10.0, 10.0, (514, ))
            self.action_space = _MockLegacySpace(-1.0, 1.0, (3, ))

            self._max_episode_steps = 50
            self._t = 0
            self._last_action = np.zeros(3, dtype = np.float32)


        def seed(self, seed = None): 

            self._rng = np.random.default_rng(seed)


        def reset(self):

            self._t = 0
            return np.zeros(514, dtype = np.float32)


        def set_actions(self, action):
            self._last_action = action 


        def step(self):

            self._t += 1
            obs = np.clip(np.random.randn(514).astype(np.float32), -10.0, 10.0)

            reward = float(np.clip(self._last_action[1], -1.0, 1.0))
            done = self._t >= self._max_episode_steps

            return obs, reward, done, {"speed": 25.0}


        def close(self):
            pass


    wrapped = AssettoCorsaGymnasiumWrapper(_MockACEnv())
    check_env(wrapped, warn = True)

    print("[OK] AssettoCorsaGymnasiumWrapper passed the SB3 check_env!")


