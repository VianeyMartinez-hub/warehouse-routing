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

