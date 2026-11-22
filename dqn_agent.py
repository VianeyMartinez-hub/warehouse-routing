import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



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

    def __init__(self, state_dim, n_actions, hidden_size=128, epsilon=None, seed=None, 
                 learning_rate=1e-3, gamma=0.99, target_update_every=500, grad_clip_norm=10., double_dqn=True):
        """
            Args:
                state_dim: how many numbers describe a situation (212 for the warehouse).
                n_actions: how many moves the robot can choose from (4 for the warehouse).
                hidden_size: how many "thinkers" are in each hidden layer.
                epsilon: an EpsilonSchedule. If None, the default schedule is used.
                seed: a number that makes the random parts repeatable, so the
                same seed gives the same results every time it runs.
                learning_rate: how big each knob nudge is
                gamma: how much future points count
                target_update_every: learning steps between photocopies
                grad_clip_norm: the biggest nudge allowed (rail just in case)
                double_dqn: True = the main network picks the next move and the
                photocopy grades it (Double DQN). False = the photocopy does
                both (plain DQN), which tends to overestimate scores.
        """

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed) #this allows for knobs of the neural network to be repeatable

        self.n_actions = n_actions
        self.epsilon = epsilon or EpsilonSchedule()
        self.rng = random.Random(seed)  # the agent's own token for exploring
        self.gamma = gamma
        self.target_update_every = target_update_every
        self.grad_clip_norm = grad_clip_norm
        self.double_dqn = double_dqn
        
        self.q_network = QNetwork(state_dim, n_actions, hidden_size) # The network that scores every move.
        self.target_network = QNetwork(state_dim, n_actions, hidden_size) # the frozen photocopy
        self.sync_target() # start as an exact copy
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=learning_rate) # the smart nudger
        self.learn_steps = 0 # counts learning steps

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

    def compute_targets(self, rewards, next_states, terminated):
        """
        Calculate the "better answer" for a batch of cards.

        better answer = reward + gamma * (best photocopy score from the next move)

        If the job is done (terminated), there is no next square, so the better
        answer is just the reward. A timeout (truncated) is not passed in here
        on purpose: the robot could have kept going, so its future still counts.

        With Double DQN, the main network chooses that next move and the
        photocopy scores it. Splitting the jobs stops the scores from drifting
        too high.

        Args:
            rewards: tensor of shape (batch_size).
            next_states: tensor of shape (batch_size, state_dim).
            terminated: tensor of 0.0 / 1.0, shape (batch_size).

        Returns:
            A tensor of shape (batch_size) with one better answer per card.
        """
        # with torch.no_grad():  # the answer key is never nudged
        #     # Best of the 4 photocopy scores, for every next square.
        #     best_next = self.target_network(next_states).max(dim=1).values
        #     # (1 - terminated) is 0 when the job is done, which removes the future part.
        #     return rewards + self.gamma * best_next * (1.0 - terminated)

        with torch.no_grad():
            target_scores = self.target_network(next_states)

            if self.double_dqn:
                # This is the double DQN, were the main network picks the best next move
                best_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
                # and the photocopy grades that chosen move. 
                best_next = target_scores.gather(1, best_actions).squeeze(1)
                # These are the same gather and squeeze steps that learn() already uses just applied to next states.
            else:
                best_next = target_scores.max(dim=1).values

            # (1 - terminated) is 0 when the job is done, which removes the future part. 
            return rewards + self.gamma * best_next * (1.0 - terminated)

    def learn(self, batch):
        """
        One learning step: compare guesses to better answers and nudge the knobs.

        Args:
            batch: the six arrays from ReplayBuffer.sample():
                (states, actions, rewards, next_states, terminated, truncated).

        Returns:
            The loss (how wrong the guesses were) as a float, for logging.
        """
        states, actions, rewards, next_states, terminated, _truncated = batch

        # Turn the NumPy arrays from the notebook into PyTorch tensors.
        states = torch.as_tensor(states, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.int64)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        next_states = torch.as_tensor(next_states, dtype=torch.float32)
        terminated = torch.as_tensor(terminated, dtype=torch.float32)

        # 1. Guess: the main network scores all 4 moves for each card, and
        #    gather() keeps only the score of the move that was actually made.
        all_scores = self.q_network(states)
        guesses = all_scores.gather(1, actions.unsqueeze(1)).squeeze(1)

        # 2. Better answer, from the frozen photocopy.
        targets = self.compute_targets(rewards, next_states, terminated)

        # 3. How wrong were we? Huber loss treats huge errors more gently than
        #    squared error, so one strange card can't yank the knobs too far.
        loss = F.smooth_l1_loss(guesses, targets)

        # 4. Nudge the knobs.
        self.optimizer.zero_grad()  # clear the blame from the last step
        loss.backward()             # backpropagation: work out each knob's blame
        # Safety rail: limit how big the nudge can be.
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.grad_clip_norm)
        self.optimizer.step()       # nudge every knob

        # 5. Every target_update_every steps, refresh the photocopy.
        self.learn_steps += 1
        if self.learn_steps % self.target_update_every == 0:
            self.sync_target()

        return float(loss.item())

    def sync_target(self):
        """Copy the main network's knobs into the target network (new photocopy)."""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path):
        """Save the trained knobs to a file, e.g. "model.pt"."""
        torch.save(self.q_network.state_dict(), path)

    def load(self, path):
        """Load knobs from a file into both the main network and the photocopy."""
        self.q_network.load_state_dict(torch.load(path))
        self.sync_target()
