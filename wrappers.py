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