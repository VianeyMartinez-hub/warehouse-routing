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

class GoalDirection(gym.ObservationWrapper):
    """Adds 4 'compass' values to the end of the observation.

        [goal row - my row, goal col - my col, charger row - my row, charger col - my col]

    The goal is the package before pickup and the delivery spot after.
    The charger values are 0 when the stage has no charger.

    We want to wrap it OUTSIDE ScaleObservation, so the coordinates are already divided by 9
    and every difference is between -1 and 1:
        GoalDirection(ScaleObservation(WarehouseEnv(stage=3)))
    """

    def __init__(self, env):
        super().__init__(env)
        old = env.observation_space
        # The 4 new values range from -1 (goal far up/left) to 1 (far down/right).
        low = np.concatenate([old.low, -np.ones(4, dtype=np.float32)]).astype(np.float32)
        high = np.concatenate([old.high, np.ones(4, dtype=np.float32)]).astype(np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, observation):
        me = observation[0:2]
        # Carrying (index 6) decides the goal: delivery spot if carrying, else package.
        goal = observation[4:6] if observation[6] > 0.5 else observation[2:4]
        # Index 211 says whether this stage has a charger.
        charger_on = observation[211] > 0.5
        to_charger = observation[209:211] - me if charger_on else np.zeros(2, dtype=np.float32)
        extra = np.concatenate([goal - me, to_charger]).astype(np.float32)
        return np.concatenate([observation, extra]).astype(np.float32)
    
        # The wrapper order is the opposite of shaping's. Shaping goes inside scaling, 
        # because it needs real grid distances. Goal direction goes outside, because after scaling,
        # the differences are already between −1 and 1, which is a good input range for the network.