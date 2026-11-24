import gymnasium as gym
import numpy as np
from gymnasium import spaces

class ScaleObservation(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        #Save max value of every box
        self.scale = env.observation_space.high.astype(np.float32) #per Vianey's code convention

        #Error handling: diving by 0 or infinity
        if not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("[FAIL] Every box needs a finite maximum greater than 0.")   
        
        #Tell everyone the new range will be 0 to 1.
        self.observation_space = spaces.Box(low = 0.0, high = 1.0, shape = env.observation_space.shape, dtype = np.float32)
    
    def observation(self, observation):
        #Return value/max for every box 
        return (observation / self.scale).astype(np.float32)


class PotentialShaping(gym.Wrapper):
    """Adds Aadvika's potential-based shaping bonus to every reward.

    The bonus is F = gamma * phi(next_obs) - phi(obs), where phi is minus the
    Manhattan distance to the current goal (package, or delivery once carrying).
    Moving closer earns a small bonus and moving away a small penalty.

    Because the bonuses telescope over an episode, they cannot change which
    policy is best (Ng, Harada & Russell, 1999); they only make the good moves
    easier to discover.

    Order matters: wrap the raw environment first, then scale.
        ScaleObservation(PotentialShaping(WarehouseEnv(stage=3)))
    The distances need real grid coordinates (0-9), not the scaled 0-1 values.

    The unshaped reward is kept in info["env_reward"] so experiments can report
    the true return and compare shaped and unshaped runs fairly.
    """

    def __init__(self, env, gamma=0.99, weight=1.0):
        super().__init__(env)
        if weight < 0:
            raise ValueError("[FAIL] Shaping weight must be 0 or greater.")
        self.gamma = gamma
        self.weight = weight
        self._last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        # Imported here so wrappers.py keeps working on branches without
        # reward_shaping.py.
        from reward_shaping import calculate_shaping_reward

        obs, reward, terminated, truncated, info = self.env.step(action)
        bonus = calculate_shaping_reward(self._last_obs, obs, self.gamma, terminated=terminated)
        self._last_obs = obs
        info = dict(info, env_reward=float(reward), shaping_bonus=float(bonus))
        return obs, float(reward + self.weight * bonus), terminated, truncated, info
