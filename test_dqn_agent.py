"""
Tests for dqn_agent.py and wrappers.py.

Run everyone's tests together with:
    python -m unittest

Each test checks one idea from the DQN agent, so if something breaks,
the failing test's name says which piece to look at.
"""

import unittest

import numpy as np
import torch

from dqn_agent import DQNAgent, EpsilonSchedule, QNetwork
from replay_buffer import ReplayBuffer
from warehouse_env import WarehouseEnv
from wrappers import ScaleObservation


STATE_DIM = 212
N_ACTIONS = 4

class FixedScores(torch.nn.Module):
    """A fake network that always returns the same 4 scores, whatever the input.
    Lets us set exact Q-values to test which move gets picked and graded."""

    def __init__(self, scores):
        super().__init__()
        self.scores = torch.tensor([scores], dtype=torch.float32)

    def forward(self, states):
        # One copy of the scores per situation in the batch.
        return self.scores.repeat(states.shape[0], 1)

def make_batch(batch_size=8, terminated=0.0, truncated=False, seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.random((batch_size, STATE_DIM), dtype=np.float32),
        rng.integers(0, N_ACTIONS, batch_size).astype(np.int64),
        np.ones(batch_size, dtype=np.float32),
        rng.random((batch_size, STATE_DIM), dtype=np.float32),
        np.full(batch_size, bool(terminated)),
        np.full(batch_size, bool(truncated)),
    )


def same_weights(net_a, net_b):
    return all(torch.equal(a, b) for a, b in zip(net_a.parameters(), net_b.parameters()))


class TestQNetwork(unittest.TestCase):
    def test_output_shape(self):
        net = QNetwork(STATE_DIM, N_ACTIONS)
        self.assertEqual(net(torch.zeros(32, STATE_DIM)).shape, (32, N_ACTIONS))

    def test_custom_hidden_size(self):
        net = QNetwork(STATE_DIM, N_ACTIONS, hidden_size=64)
        self.assertEqual(net(torch.zeros(1, STATE_DIM)).shape, (1, N_ACTIONS))

    def test_knob_count(self):
        # 212*128 + 128  +  128*128 + 128  +  128*4 + 4  =  44,292 knobs
        net = QNetwork(STATE_DIM, N_ACTIONS)
        self.assertEqual(sum(p.numel() for p in net.parameters()), 44_292)


class TestEpsilonSchedule(unittest.TestCase):
    def test_linear_decay(self):
        schedule = EpsilonSchedule(start=1.0, end=0.1, decay_steps=100)
        self.assertAlmostEqual(schedule.value(0), 1.0)
        self.assertAlmostEqual(schedule.value(50), 0.55)
        self.assertAlmostEqual(schedule.value(100), 0.1)

    def test_stays_at_end_after_decay(self):
        schedule = EpsilonSchedule(start=1.0, end=0.1, decay_steps=100)
        self.assertAlmostEqual(schedule.value(10_000), 0.1)

    def test_invalid_values_raise(self):
        with self.assertRaises(ValueError):
            EpsilonSchedule(start=0.1, end=0.5)
        with self.assertRaises(ValueError):
            EpsilonSchedule(decay_steps=0)


class TestActionSelection(unittest.TestCase):
    def test_full_exploration_is_roughly_uniform(self):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, epsilon=EpsilonSchedule(1.0, 1.0, 1), seed=0)
        actions = [agent.select_action(np.zeros(STATE_DIM), step=0) for _ in range(4000)]
        counts = np.bincount(actions, minlength=N_ACTIONS)
        for count in counts:
            self.assertGreater(count, 850)
            self.assertLess(count, 1150)

    def test_greedy_picks_highest_q_value(self):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, seed=0)
        state = np.random.default_rng(0).random(STATE_DIM, dtype=np.float32)
        expected = int(np.argmax(agent.q_values(state)))
        for _ in range(20):
            self.assertEqual(agent.select_action(state, step=0, greedy=True), expected)

    def test_returns_valid_python_int(self):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, seed=0)
        action = agent.select_action(np.zeros(STATE_DIM), step=0)
        self.assertIsInstance(action, int)
        self.assertTrue(WarehouseEnv().action_space.contains(action))


class TestTargetNetwork(unittest.TestCase):
    def test_starts_as_copy(self):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, seed=0)
        self.assertTrue(same_weights(agent.q_network, agent.target_network))

    def test_frozen_between_syncs_and_copied_at_sync(self):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, target_update_every=3, seed=0)
        before = [p.clone() for p in agent.target_network.parameters()]
        batch = make_batch()

        agent.learn(batch)
        agent.learn(batch)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, agent.target_network.parameters())))
        self.assertFalse(same_weights(agent.q_network, agent.target_network))

        agent.learn(batch)  # third step triggers the sync
        self.assertTrue(same_weights(agent.q_network, agent.target_network))


class TestLearningTargets(unittest.TestCase):
    def setUp(self):
        self.agent = DQNAgent(STATE_DIM, N_ACTIONS, gamma=0.9, seed=0)
        # Make every target-network Q-value exactly 2.0 so targets are easy to check.
        with torch.no_grad():
            for p in self.agent.target_network.parameters():
                p.zero_()
            self.agent.target_network.layers[-1].bias.fill_(2.0)
        self.rewards = torch.tensor([5.0])
        self.next_states = torch.zeros(1, STATE_DIM)

    def test_terminated_uses_reward_only(self):
        target = self.agent.compute_targets(self.rewards, self.next_states, torch.tensor([1.0]))
        self.assertAlmostEqual(target.item(), 5.0)

    def test_not_terminated_adds_discounted_future(self):
        target = self.agent.compute_targets(self.rewards, self.next_states, torch.tensor([0.0]))
        self.assertAlmostEqual(target.item(), 5.0 + 0.9 * 2.0, places=5)

    def test_truncated_still_bootstraps(self):
        # A time-limit cutoff (truncated) must NOT be treated as terminal.
        agent = self.agent
        captured = {}
        original = agent.compute_targets

        def spy(rewards, next_states, terminated):
            captured["terminated"] = terminated.clone()
            return original(rewards, next_states, terminated)

        agent.compute_targets = spy
        agent.learn(make_batch(batch_size=4, terminated=False, truncated=True))
        self.assertTrue(torch.all(captured["terminated"] == 0))

class TestDoubleDQN(unittest.TestCase):
    """Example table:
                     Up  Down  Left  Right
        Main net      5    9     3     4    -> picks Down
        Photocopy     6    7     2    10    -> Down is worth 7, its own max is 10
    """

    def make_agent(self, double_dqn):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, gamma=0.9, seed=0, double_dqn=double_dqn)
        agent.q_network = FixedScores([5, 9, 3, 4])
        agent.target_network = FixedScores([6, 7, 2, 10])
        return agent

    def targets(self, agent, terminated=0.0):
        rewards = torch.tensor([0.0])
        next_states = torch.zeros(1, STATE_DIM)
        return agent.compute_targets(rewards, next_states, torch.tensor([terminated]))

    def test_double_dqn_is_default(self):
        self.assertTrue(DQNAgent(STATE_DIM, N_ACTIONS, seed=0).double_dqn)

    def test_double_dqn_main_net_picks_photocopy_grades(self):
        # Main net picks Down; photocopy grades Down as 7.
        target = self.targets(self.make_agent(double_dqn=True))
        self.assertAlmostEqual(target.item(), 0.9 * 7, places=5)

    def test_plain_dqn_uses_photocopy_max(self):
        # Photocopy picks AND grades: its own max is 10 (Right).
        target = self.targets(self.make_agent(double_dqn=False))
        self.assertAlmostEqual(target.item(), 0.9 * 10, places=5)

    def test_double_dqn_target_is_never_higher(self):
        # Grading the main net's pick can never beat the photocopy's own max.
        double = self.targets(self.make_agent(double_dqn=True)).item()
        plain = self.targets(self.make_agent(double_dqn=False)).item()
        self.assertLessEqual(double, plain)

    def test_terminated_ignores_future_in_both_modes(self):
        for double_dqn in (True, False):
            target = self.targets(self.make_agent(double_dqn), terminated=1.0)
            self.assertAlmostEqual(target.item(), 0.0)


class TestLearning(unittest.TestCase):
    def test_loss_decreases_on_repeated_batch(self):
        agent = DQNAgent(STATE_DIM, N_ACTIONS, target_update_every=10_000, seed=0)
        batch = make_batch(batch_size=32, terminated=True)
        first = agent.learn(batch)
        for _ in range(200):
            last = agent.learn(batch)
        self.assertLess(last, first * 0.1)

    def test_learns_from_real_replay_buffer(self):
        env = ScaleObservation(WarehouseEnv(stage=1))
        buffer = ReplayBuffer(capacity=100)
        agent = DQNAgent(STATE_DIM, N_ACTIONS, seed=0)
        state, _ = env.reset(seed=0)
        for step in range(40):
            action = agent.select_action(state, step)
            next_state, reward, terminated, truncated, _ = env.step(action)
            buffer.push(state, action, reward, next_state, terminated, truncated)
            state = next_state
        loss = agent.learn(buffer.sample(16))
        self.assertTrue(np.isfinite(loss))

    def test_save_and_load_round_trip(self):
        import os
        import tempfile

        agent = DQNAgent(STATE_DIM, N_ACTIONS, seed=0)
        other = DQNAgent(STATE_DIM, N_ACTIONS, seed=1)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pt")
            agent.save(path)
            other.load(path)
        self.assertTrue(same_weights(agent.q_network, other.q_network))
        self.assertTrue(same_weights(other.q_network, other.target_network))


class TestScaleObservation(unittest.TestCase):
    def test_values_between_zero_and_one(self):
        env = ScaleObservation(WarehouseEnv(stage=1))
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs.shape, (STATE_DIM,))
        self.assertEqual(obs.dtype, np.float32)
        for action in (3, 3, 3, 3, 1, 1, 1, 1):
            obs, *_ = env.step(action)
            self.assertTrue(np.all((obs >= 0) & (obs <= 1)))

    def test_known_values(self):
        env = ScaleObservation(WarehouseEnv(stage=1))
        obs, _ = env.reset(seed=0)
        self.assertAlmostEqual(obs[207], 1.0)          # battery 100 / 100
        self.assertAlmostEqual(obs[4], 4 / 9, places=6)  # delivery row 4 / 9
        obs, *_ = env.step(3)                           # move right to (0, 1)
        self.assertAlmostEqual(obs[1], 1 / 9, places=6)


if __name__ == "__main__":
    unittest.main()