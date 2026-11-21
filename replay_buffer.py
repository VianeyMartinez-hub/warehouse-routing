
import random
from collections import deque

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("Capacity must be a positive integer.")
        #create deque with maximum capacity to store experiences
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, terminated, truncated):
        experience = (
            np.array(state, dtype=np.float32, copy=True),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32, copy=True),
            bool(terminated),
            bool(truncated)
        )
        #append one experience to replay buffer
        self.buffer.append(experience)

    def sample(self, batch_size):
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("Batch size must be an integer.")

        if batch_size <= 0 or batch_size > len(self.buffer):
            raise ValueError("Invalid batch size.")
        # select random experience 
        batch = random.sample(list(self.buffer), batch_size)
        #separate experience to different variables
        states, actions, rewards, next_states, terminated, truncated = zip(*batch)

        return (
            np.stack(states),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.stack(next_states),
            np.array(terminated, dtype=np.bool_),
            np.array(truncated, dtype=np.bool_)
        )

    def __len__(self):
        return len(self.buffer)
