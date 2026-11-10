import unittest

import numpy as np
from gymnasium import spaces

from warehouse_env import WarehouseEnv


class TestWarehouseEnv(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnv(stage=1)

    def test_spaces_and_grid(self):
        self.assertEqual(self.env.grid_size, 10)
        self.assertEqual(self.env.max_steps, 200)
        self.assertIsInstance(self.env.action_space, spaces.Discrete)
        self.assertEqual(self.env.action_space.n, 4)
        self.assertEqual(self.env.action_space.start, 0)
        self.assertFalse(self.env.action_space.contains(-1))
        self.assertFalse(self.env.action_space.contains(4))
        self.assertIsInstance(self.env.observation_space, spaces.Box)

    def test_initial_observation(self):
        obs, info = self.env.reset(seed=0)
        self.assertEqual(obs.shape, (212,))
        self.assertEqual(obs.dtype, np.dtype(np.float32))
        self.assertTrue(self.env.observation_space.contains(obs))
        np.testing.assert_array_equal(obs[:7], [0, 0, 0, 4, 4, 4, 0])
        np.testing.assert_array_equal(obs[7:207], np.zeros(200))
        np.testing.assert_array_equal(obs[207:], [100, 0, 0, 0, 0])
        self.assertEqual(info, {"delivered": False})

    def test_reset_restores_state(self):
        # Change state directly because movement is not implemented yet.
        self.env.forklift_position = (3, 4)
        self.env.package_position = (2, 2)
        self.env.delivery_position = (8, 8)
        self.env.carrying = True
        self.env.delivered = True
        self.env.step_count = 50

        obs, info = self.env.reset()

        self.assertEqual(self.env.forklift_position, (0, 0))
        self.assertEqual(self.env.package_position, (0, 4))
        self.assertEqual(self.env.delivery_position, (4, 4))
        self.assertFalse(self.env.carrying)
        self.assertFalse(self.env.delivered)
        self.assertEqual(self.env.step_count, 0)
        np.testing.assert_array_equal(obs[:7], [0, 0, 0, 4, 4, 4, 0])
        self.assertEqual(info, {"delivered": False})

    def test_seeded_resets(self):
        obs1, info1 = self.env.reset(seed=42)
        random1 = self.env.np_random.integers(0, 1000, size=10)
        obs2, info2 = self.env.reset(seed=42)
        random2 = self.env.np_random.integers(0, 1000, size=10)

        np.testing.assert_array_equal(obs1, obs2)
        np.testing.assert_array_equal(random1, random2)
        self.assertEqual(info1, info2)

    def test_returned_observation_is_independent(self):
        obs, info = self.env.reset()
        obs[:] = -1
        info["delivered"] = True
        next_obs, next_info = self.env.reset()
        self.assertTrue(self.env.observation_space.contains(next_obs))
        self.assertEqual(self.env.forklift_position, (0, 0))
        self.assertEqual(next_info, {"delivered": False})

    def test_unimplemented_features(self):
        with self.assertRaises(NotImplementedError):
            self.env.step(0)
        for stage in range(2, 6):
            with self.subTest(stage=stage):
                with self.assertRaises(NotImplementedError):
                    WarehouseEnv(stage=stage)


if __name__ == "__main__":
    unittest.main()
