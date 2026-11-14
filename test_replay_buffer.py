
import unittest
import numpy as np

from replay_buffer import ReplayBuffer


class TestReplayBuffer(unittest.TestCase):

    def setUp(self):
        """Create a fresh replay buffer before each test."""
        self.buffer = ReplayBuffer(capacity=3)

        self.state = np.zeros(212, dtype=np.float32)
        self.next_state = np.ones(212, dtype=np.float32)

    def test_push_adds_transition(self):
        #test to make sure push adds an experience to the buffer
        """Test that push() adds one experience to the buffer."""
        self.buffer.push(
            self.state, 3, -1, self.next_state, False, False
        )

        self.assertEqual(len(self.buffer), 1)

    def test_sample_returns_correct_shapes(self):
        #test to make sure sample returns arrays with correct shapes
        """Test that sample() returns arrays with the expected shapes."""
        for _ in range(3):
            self.buffer.push(
                self.state, 3, -1, self.next_state, False, False
            )

        states, actions, rewards, next_states, terminated, truncated = (
            self.buffer.sample(2)
        )

        self.assertEqual(states.shape, (2, 212))
        self.assertEqual(actions.shape, (2,))
        self.assertEqual(rewards.shape, (2,))
        self.assertEqual(next_states.shape, (2, 212))
        self.assertEqual(terminated.shape, (2,))
        self.assertEqual(truncated.shape, (2,))

    def test_buffer_respects_capacity(self):
        #oldest experience is removed when buffer is full and new experience is added
        """Test that old experiences are removed when capacity is reached."""
        for i in range(5):
            self.buffer.push(
                self.state, i, -1, self.next_state, False, False
            )

        self.assertEqual(len(self.buffer), 3)

    def test_sample_preserves_termination_flags(self):
        #ensuring termintaed and truncated flags are stored separately
        """Test that terminated and truncated are stored separately."""
        self.buffer.push(
            self.state, 1, 10, self.next_state, True, False
        )
        self.buffer.push(
            self.state, 2, -1, self.next_state, False, True
        )

        _, actions, _, _, terminated, truncated = self.buffer.sample(2)

        results = {
            int(action): (bool(term), bool(trunc))
            for action, term, trunc in zip(actions, terminated, truncated)
        }

        self.assertEqual(results[1], (True, False))
        self.assertEqual(results[2], (False, True))

    def test_sample_rejects_invalid_batch_size(self):
        #rejects sample with invalid batch sizes
        """Test that invalid batch sizes raise ValueError."""
        self.buffer.push(
            self.state, 3, -1, self.next_state, False, False
        )

        invalid_sizes = [0, -1, 2, 1.5, True]

        for size in invalid_sizes:
            with self.subTest(batch_size=size):
                with self.assertRaises(ValueError):
                    self.buffer.sample(size)

    def test_invalid_capacity_raises_error(self):
        #ensures buffer rejects invalid capcities
        """Test that the buffer rejects invalid capacities."""
        for capacity in [0, -1, 1.5, True]:
            with self.subTest(capacity=capacity):
                with self.assertRaises(ValueError):
                    ReplayBuffer(capacity)


if __name__ == "__main__":
    unittest.main()
