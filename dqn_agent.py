import random
import numpy as np
import torch
import torch.nn as nn



class QNetwork(nn.Module):
    """The robot's brain: reads the warehouse form and scores every move.

    Takes the observation (212 numbers for the warehouse) and returns one
    Q-value per action (4 for the warehouse: up, down, left, right).
    A higher Q-value means the move is expected to lead to more total points. 
    """

    def __init__(self, state_dim, n_actions, hidden_size=128):
        """
        Build line of production (layers of the network)
        Args:   
            state_dim: how many numbers describe a situation (212 for the
                warehouse, 4 for CartPole).
            n_actions: how many moves the robot can choose from (4 for the
                warehouse, 2 for CartPole).
            hidden_size: how many "thinkers" are in each hidden layer.
        """
        
        super().__init__()

        # ReLU: Rectified Linear Unit -> "if a number is negative, change its value to 0. Otherwise, leave it as it is."
        # This lets each thinker act like an on/off
        # detector, so the network can learn rules like "carrying -> go to drop-off".
        
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_size), # layer 1: multiply and add
            nn.ReLU(), # negative becomes 0
            nn.Linear(hidden_size, hidden_size), # layer 2: multiply and add
            nn.ReLU(), # negative becomes 0
            nn.Linear(hidden_size, n_actions), # output: one score per move (no ReLU)
        )

    def forward(self, states):
        """Score every move for a batch of situations.

        PyTorch calls this automatically when you write `network(states)`.

        Args:
            states: a tensor of shape (batch_size, state_dim), one row per
                situation.

        Returns:
            A tensor of shape (batch_size, n_actions): one Q-value per move,
            per situation.
        """
        # Send the states through the line of production and 
        # return the result.
        return self.layers(states)

class EpsilonSchedule:
    """
        Decides how often should a robot explores (make a random move)

        Epsilon starts high (explore a lot while the brain knows nothing) and
        gets smaller, almost like a straight line to a small floor, which means 
        that is is using what it learned.
    """

    def __init__(self, start=1.0, end=0.05, decay_steps=10000):
        """
            Args:
                start: epsilon at step 0 (1.0 = every move is random).
                end: the smallest epsilon, reached after decay_steps moves.
                    Kept above 0 so the robot stays a little curious in case it
                    overlooked something.
                decay_steps: how many moves it takes to get smaller from start to end. 
        """
        # Catch impossible settings early instead of training with them to avoid failures.
        if not 0.0 <= end <= start <= 1.0:
            raise ValueError("[FAIL] Epsilon values must satisfy 0 <= end <= start <= 1.")
        if decay_steps <= 0:
            raise ValueError("[FAIL] decay_steps must be greater than 0.")

        self.start = start
        self.end = end
        self.decay_steps = decay_steps

    def value(self, step):
        """
            Return epsilon at move number determined by 'step'
        """
        # How far along the decay we are: 0.0 at the start, 1.0 when finished.
        # min(..., 1.0) keeps epsilon at the floor after decay_steps.
        fraction = min(max(step, 0) / self.decay_steps, 1.0)
        return self.start + fraction * (self.end - self.start)

class DQNAgent:
    """
        This is the complete robot brain:
        - Picks moves
        - Learns from its moves
    """

    def __init__(self, state_dim, n_actions, hidden_size=128, epsilon=None, seed=None):
        """
            Args:
                state_dim: how many numbers describe a situation (212 for the warehouse).
                n_actions: how many moves the robot can choose from (4 for the warehouse).
                hidden_size: how many "thinkers" are in each hidden layer.
                epsilon: an EpsilonSchedule. If None, the default schedule is used.
                seed: a number that makes the random parts repeatable, so the
                same seed gives the same results every time it runs.
        """

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed) #this allows for knobs of the neural network to be repeatable

        self.n_actions = n_actions
        self.epsilon = epsilon or EpsilonSchedule()
        self.rng = random.Random(seed)  # the agent's own token for exploring

        # The network that scores every move.
        self.q_network = QNetwork(state_dim, n_actions, hidden_size)

    def q_values(self, state):
        """
            Return the 4 scores (Q-values) for one situation, as a NumPy array.
            No gradient means that we are only looking at scores, not learning. 
        """

        with torch.no_grad():
            s = torch.as_tensor(np.asarray(state), dtype=torch.float32)
            # The network expects a set of situations, so turn one form into
            # a batch of 1 (unsqueeze in the code), then take the single row back out
            # (squeeze).
            return self.q_network(s.unsqueeze(0)).squeeze(0).numpy()

    def select_action(self, state, step=0, greedy=False):
        """Pick a move with epsilon-greedy.

        With probability epsilon: a random move (explore).
        Otherwise: the move with the highest score (exploit).

        Args:
            state: the current situation (the 212 numbers).
            step: how many moves have been made so far, sets epsilon.
            greedy: True turns exploring off. We use this when testing the robot.

        Returns:
            The chosen move as an integer: 0=up, 1=down, 2=left, 3=right.
        """
        epsilon = 0.0 if greedy else self.epsilon.value(step)

        # Flip the weighted token: rng.random() is a number between 0 and 1.
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.n_actions)  # explore: 0, 1, 2 or 3

        # Exploit: gives the position of the highest score.
        return int(self.q_values(state).argmax())