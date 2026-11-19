import unittest
from collections import deque

import numpy as np
from gymnasium import spaces

from warehouse_env import WarehouseEnv


def find_path(start, goal, walls):
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        (row, column), actions = queue.popleft()
        if (row, column) == goal:
            return actions
        for action, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            cell = (row + dr, column + dc)
            if (0 <= cell[0] < 10 and 0 <= cell[1] < 10
                    and cell not in walls and cell not in visited):
                visited.add(cell)
                queue.append((cell, actions + [action]))
    raise AssertionError("No path to the goal.")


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
        # Change the episode state to check that reset clears everything.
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
        for stage in range(4, 6):
            with self.subTest(stage=stage):
                with self.assertRaises(NotImplementedError):
                    WarehouseEnv(stage=stage)

    def test_movement_in_all_directions(self):
        for action, expected in enumerate(((3, 4), (5, 4), (4, 3), (4, 5))):
            with self.subTest(action=action):
                self.env.reset()
                self.env.forklift_position = (4, 4)
                obs, reward, terminated, truncated, info = self.env.step(action)
                self.assertEqual(self.env.forklift_position, expected)
                np.testing.assert_array_equal(obs[:2], expected)
                self.assertTrue(self.env.observation_space.contains(obs))
                self.assertEqual(reward, -1)
                self.assertEqual(self.env.step_count, 1)
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info, {"delivered": False})

    def test_boundaries(self):
        for action, position in enumerate(((0, 4), (9, 4), (4, 0), (4, 9))):
            with self.subTest(action=action):
                self.env.reset()
                self.env.forklift_position = position
                obs, reward, terminated, truncated, info = self.env.step(action)
                self.assertEqual(self.env.forklift_position, position)
                np.testing.assert_array_equal(obs[:2], position)
                self.assertTrue(self.env.observation_space.contains(obs))
                self.assertEqual(reward, -2)
                self.assertEqual(self.env.step_count, 1)
                self.assertFalse(terminated)
                self.assertFalse(truncated)

    def test_valid_and_blocked_moves_count(self):
        for action in (0, 3, 2, 2):
            self.env.step(action)
        self.assertEqual(self.env.step_count, 4)
        self.assertEqual(self.env.forklift_position, (0, 0))

    def test_invalid_actions_leave_state_unchanged(self):
        for action in (-1, 4, 10, 1.5, "right", None):
            with self.subTest(action=action):
                with self.assertRaisesRegex(ValueError, "Action must be"):
                    self.env.step(action)
                self.assertEqual(self.env.forklift_position, (0, 0))
                self.assertEqual(self.env.step_count, 0)

    def test_episode_limit(self):
        # Alternate valid moves so the forklift stays inside the grid.
        for step in range(1, 201):
            action = 3 if step % 2 else 2
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.assertEqual(self.env.step_count, step)
            self.assertEqual(reward, -1)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 200)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            self.env.step(3)
        self.assertEqual(self.env.step_count, 200)
        self.assertEqual(self.env.forklift_position, (0, 0))

    def test_blocked_moves_reach_episode_limit(self):
        for step in range(1, 201):
            obs, reward, terminated, truncated, info = self.env.step(0)
            self.assertEqual(reward, -2)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 200)
        self.assertEqual(self.env.forklift_position, (0, 0))
        self.assertEqual(self.env.step_count, 200)

    def test_reset_after_movement_and_timeout(self):
        self.env.step(3)
        obs, info = self.env.reset()
        np.testing.assert_array_equal(obs[:2], [0, 0])
        self.assertEqual(self.env.step_count, 0)
        for _ in range(200):
            self.env.step(0)
        self.env.reset()
        self.assertEqual(self.env.step_count, 0)
        obs, reward, terminated, truncated, info = self.env.step(3)
        np.testing.assert_array_equal(obs[:2], [0, 1])
        self.assertEqual(self.env.step_count, 1)
        self.assertFalse(truncated)

    def test_step_observations_are_independent(self):
        first_obs, _, _, _, _ = self.env.step(3)
        second_obs, _, _, _, _ = self.env.step(3)
        np.testing.assert_array_equal(first_obs[:2], [0, 1])
        second_obs[:] = -1
        self.assertEqual(self.env.forklift_position, (0, 2))

    def test_delivery_requires_package(self):
        initial_obs, _ = self.env.reset()
        for action in (1, 1, 1, 1, 3, 3, 3, 3):
            obs, reward, terminated, truncated, info = self.env.step(action)
            np.testing.assert_array_equal(obs[2:], initial_obs[2:])
            self.assertEqual(reward, -1)
            self.assertFalse(terminated)
            self.assertFalse(self.env.carrying)
            self.assertEqual(info, {"delivered": False})
        self.assertEqual(self.env.forklift_position, (4, 4))

    def test_automatic_pickup(self):
        for column in range(1, 5):
            obs, reward, terminated, truncated, info = self.env.step(3)
            self.assertEqual(self.env.forklift_position, (0, column))
            self.assertEqual(self.env.carrying, column == 4)
            self.assertEqual(obs[6], int(column == 4))
            np.testing.assert_array_equal(obs[2:4], [0, 4])
            self.assertTrue(self.env.observation_space.contains(obs))
            self.assertEqual(reward, -1)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info, {"delivered": False})
        self.assertEqual(self.env.step_count, 4)

    def test_movement_and_revisiting_package_while_carrying(self):
        for _ in range(4):
            self.env.step(3)
        for action, position in ((1, (1, 4)), (0, (0, 4)), (2, (0, 3)), (3, (0, 4))):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.assertEqual(self.env.forklift_position, position)
            self.assertTrue(self.env.carrying)
            self.assertEqual(obs[6], 1)
            np.testing.assert_array_equal(obs[2:4], [0, 4])
            self.assertEqual(reward, -1)
            self.assertFalse(terminated)
        obs, reward, terminated, truncated, info = self.env.step(0)
        self.assertEqual(reward, -2)
        self.assertEqual(obs[6], 1)
        self.assertEqual(self.env.step_count, 9)

    def test_reset_after_pickup(self):
        for _ in range(4):
            self.env.step(3)
        self.assertTrue(self.env.carrying)
        obs, info = self.env.reset()
        self.assertFalse(self.env.carrying)
        self.assertEqual(obs[6], 0)
        np.testing.assert_array_equal(obs[:4], [0, 0, 0, 4])
        self.assertEqual(self.env.step_count, 0)
        self.assertEqual(info, {"delivered": False})

    def test_complete_delivery_route(self):
        total_reward = 0
        for step, action in enumerate((3, 3, 3, 3, 1, 1, 1, 1), start=1):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            self.assertEqual(reward, 20 if step == 8 else -1)
            self.assertEqual(terminated, step == 8)
            self.assertFalse(truncated)
            self.assertEqual(info, {"delivered": step == 8})
            self.assertTrue(self.env.observation_space.contains(obs))
        self.assertEqual(self.env.forklift_position, (4, 4))
        self.assertEqual(self.env.step_count, 8)
        self.assertEqual(total_reward, 13)
        self.assertTrue(self.env.delivered)
        self.assertFalse(self.env.carrying)
        np.testing.assert_array_equal(obs[:7], [4, 4, 0, 4, 4, 4, 0])

    def test_actions_after_delivery_require_reset(self):
        for action in (3, 3, 3, 3, 1, 1, 1, 1):
            self.env.step(action)
        for action in range(4):
            with self.subTest(action=action):
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    self.env.step(action)
        self.assertEqual(self.env.forklift_position, (4, 4))
        self.assertEqual(self.env.step_count, 8)
        self.assertTrue(self.env.delivered)

    def test_reset_allows_another_delivery(self):
        for _ in range(2):
            obs, info = self.env.reset()
            np.testing.assert_array_equal(obs[:7], [0, 0, 0, 4, 4, 4, 0])
            self.assertEqual(self.env.step_count, 0)
            self.assertFalse(self.env.carrying)
            self.assertFalse(self.env.delivered)
            self.assertEqual(info, {"delivered": False})
            for action in (3, 3, 3, 3, 1, 1, 1, 1):
                obs, reward, terminated, truncated, info = self.env.step(action)
            self.assertEqual(reward, 20)
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info, {"delivered": True})
            self.assertEqual(self.env.step_count, 8)

    def test_delivery_on_step_200(self):
        # Use blocked moves to delay the eight-move delivery route.
        for _ in range(192):
            self.env.step(0)
        for action in (3, 3, 3, 3, 1, 1, 1):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
        self.assertEqual(self.env.step_count, 199)
        obs, reward, terminated, truncated, info = self.env.step(1)
        self.assertEqual(self.env.step_count, 200)
        self.assertEqual(self.env.forklift_position, (4, 4))
        self.assertEqual(reward, 20)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info, {"delivered": True})
        with self.assertRaisesRegex(RuntimeError, "reset"):
            self.env.step(1)


    def test_wall_maps_for_both_stages(self):
        for stage in (1, 2):
            with self.subTest(stage=stage):
                env = WarehouseEnv(stage=stage)
                obs, _ = env.reset(seed=0)
                expected = np.zeros((10, 10), dtype=np.float32)
                if stage == 2:
                    expected[2, 3:6] = 1
                np.testing.assert_array_equal(obs[7:107].reshape(10, 10), expected)
                self.assertEqual(env.walls, {(2, 3), (2, 4), (2, 5)} if stage == 2 else set())
                self.assertEqual(obs.shape, (212,))
                self.assertEqual(obs.dtype, np.float32)
                self.assertTrue(env.observation_space.contains(obs))
                np.testing.assert_array_equal(obs[107:207], np.zeros(100))
                np.testing.assert_array_equal(obs[207:], [100, 0, 0, 0, 0])

    def test_stage2_wall_collisions(self):
        env = WarehouseEnv(stage=2)
        # Try entering each wall from every neighboring cell that is open.
        for row, column in sorted(env.walls):
            for action, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                start = (row - dr, column - dc)
                if start in env.walls:
                    continue
                with self.subTest(wall=(row, column), action=action):
                    env.reset()
                    env.forklift_position = start
                    obs, reward, terminated, truncated, info = env.step(action)
                    self.assertEqual(env.forklift_position, start)
                    np.testing.assert_array_equal(obs[:2], start)
                    self.assertEqual(reward, -2)
                    self.assertEqual(env.step_count, 1)
                    self.assertFalse(terminated)
                    self.assertFalse(truncated)
                    self.assertEqual(info, {"delivered": False})

    def test_stage2_complete_delivery_route(self):
        env = WarehouseEnv(stage=2)
        total_reward = 0
        route = [3] * 4 + [1] + [3] * 2 + [1] * 3 + [2] * 2
        for step, action in enumerate(route, start=1):
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            self.assertNotIn(env.forklift_position, env.walls)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(reward, 20 if step == 12 else -1)
            self.assertEqual(terminated, step == 12)
            self.assertFalse(truncated)
            self.assertEqual(info, {"delivered": step == 12})
            self.assertEqual(obs[6], int(4 <= step < 12))
            np.testing.assert_array_equal(obs[2:4], [0, 4])
        self.assertEqual(env.forklift_position, (4, 4))
        self.assertEqual(env.step_count, 12)
        self.assertEqual(total_reward, 9)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(3)

    def test_stage2_reset_restores_walls(self):
        env = WarehouseEnv(stage=2)
        initial_obs, _ = env.reset()
        for action in [3] * 4 + [1] + [3] * 2 + [1] * 3 + [2] * 2:
            env.step(action)
        env.walls.clear()
        obs, info = env.reset()
        np.testing.assert_array_equal(obs, initial_obs)
        self.assertEqual(env.stage, 2)
        self.assertEqual(env.walls, {(2, 3), (2, 4), (2, 5)})
        self.assertEqual(env.step_count, 0)
        self.assertFalse(env.carrying)
        self.assertFalse(env.delivered)
        self.assertEqual(info, {"delivered": False})

    def test_stage2_wall_collisions_reach_step_limit(self):
        env = WarehouseEnv(stage=2)
        for action in [3] * 4 + [1]:
            env.step(action)
        for step in range(6, 201):
            obs, reward, terminated, truncated, info = env.step(1)
            np.testing.assert_array_equal(obs[:2], [1, 4])
            self.assertEqual(reward, -2)
            self.assertEqual(env.step_count, step)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 200)
            self.assertEqual(info, {"delivered": False})
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(3)

    def test_stage2_delivery_on_step_200(self):
        env = WarehouseEnv(stage=2)
        for _ in range(188):
            env.step(0)
        route = [3] * 4 + [1] + [3] * 2 + [1] * 3 + [2] * 2
        for action in route[:-1]:
            _, _, terminated, truncated, _ = env.step(action)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
        _, reward, terminated, truncated, info = env.step(route[-1])
        self.assertEqual(env.step_count, 200)
        self.assertEqual(reward, 20)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info, {"delivered": True})


    def test_stage3_locations_and_observation(self):
        env = WarehouseEnv(stage=3)
        for seed in range(50):
            with self.subTest(seed=seed):
                obs, info = env.reset(seed=seed)
                self.assertEqual(env.walls, {(2, 3), (2, 4), (2, 5)})
                self.assertEqual(env.forklift_position, (0, 0))
                self.assertNotEqual(env.package_position, env.delivery_position)
                for position in (env.package_position, env.delivery_position):
                    self.assertNotIn(position, env.walls)
                    self.assertNotEqual(position, (0, 0))
                    self.assertTrue(all(0 <= coordinate < 10 for coordinate in position))
                np.testing.assert_array_equal(obs[:2], [0, 0])
                np.testing.assert_array_equal(obs[2:4], env.package_position)
                np.testing.assert_array_equal(obs[4:6], env.delivery_position)
                expected_walls = np.zeros((10, 10))
                expected_walls[2, 3:6] = 1
                np.testing.assert_array_equal(obs[7:107].reshape(10, 10), expected_walls)
                np.testing.assert_array_equal(obs[107:207], np.zeros(100))
                np.testing.assert_array_equal(obs[207:], [100, 0, 0, 0, 0])
                self.assertEqual(obs.shape, (212,))
                self.assertEqual(obs.dtype, np.float32)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertFalse(env.carrying)
                self.assertFalse(env.delivered)
                self.assertEqual(env.step_count, 0)
                self.assertEqual(info, {"delivered": False})

    def test_stage3_seeded_reset_sequences(self):
        first = WarehouseEnv(stage=3)
        second = WarehouseEnv(stage=3)
        original, _ = first.reset(seed=42)
        repeated, _ = first.reset(seed=42)
        np.testing.assert_array_equal(original, repeated)
        matching, _ = second.reset(seed=42)
        np.testing.assert_array_equal(original, matching)
        layouts = {tuple(original[2:6])}
        for _ in range(10):
            obs, _ = first.reset()
            matching, _ = second.reset()
            np.testing.assert_array_equal(obs, matching)
            layouts.add(tuple(obs[2:6]))
        self.assertGreater(len(layouts), 1)


    def test_stage3_randomized_pickup_and_delivery(self):
        env = WarehouseEnv(stage=3)
        for seed in (0, 7, 19, 42, 4320):
            with self.subTest(seed=seed):
                initial_obs, _ = env.reset(seed=seed)
                pickup_path = find_path((0, 0), env.package_position, env.walls)
                delivery_path = find_path(env.package_position, env.delivery_position, env.walls)
                total_reward = 0
                for action in pickup_path:
                    obs, reward, terminated, truncated, info = env.step(action)
                    self.assertEqual(reward, -1)
                    self.assertFalse(terminated)
                    self.assertFalse(truncated)
                    total_reward += reward
                self.assertEqual(env.forklift_position, env.package_position)
                self.assertTrue(env.carrying)
                self.assertEqual(obs[6], 1)
                for step, action in enumerate(delivery_path, start=1):
                    obs, reward, terminated, truncated, info = env.step(action)
                    final = step == len(delivery_path)
                    self.assertEqual(reward, 20 if final else -1)
                    self.assertEqual(terminated, final)
                    self.assertFalse(truncated)
                    self.assertEqual(info["delivered"], final)
                    self.assertTrue(env.observation_space.contains(obs))
                    np.testing.assert_array_equal(obs[2:6], initial_obs[2:6])
                    total_reward += reward
                length = len(pickup_path) + len(delivery_path)
                self.assertEqual(env.step_count, length)
                self.assertEqual(total_reward, 21 - length)
                self.assertEqual(env.forklift_position, env.delivery_position)
                self.assertFalse(env.carrying)
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    env.step(0)
                obs, info = env.reset()
                self.assertEqual(env.forklift_position, (0, 0))
                self.assertFalse(env.carrying)
                self.assertFalse(env.delivered)
                self.assertEqual(env.step_count, 0)
                self.assertEqual(info, {"delivered": False})

    def test_stage3_timeout(self):
        env = WarehouseEnv(stage=3)
        env.reset(seed=0)
        for step in range(1, 201):
            obs, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, -2)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 200)
            self.assertEqual(info, {"delivered": False})
        self.assertEqual(env.step_count, 200)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(3)

    def test_stage3_delivery_on_step_200(self):
        env = WarehouseEnv(stage=3)
        env.reset(seed=42)
        route = (find_path((0, 0), env.package_position, env.walls)
                 + find_path(env.package_position, env.delivery_position, env.walls))
        for _ in range(200 - len(route)):
            env.step(0)
        for action in route[:-1]:
            _, _, terminated, truncated, _ = env.step(action)
            self.assertFalse(terminated)
            self.assertFalse(truncated)
        _, reward, terminated, truncated, info = env.step(route[-1])
        self.assertEqual(env.step_count, 200)
        self.assertEqual(reward, 20)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info, {"delivered": True})


if __name__ == "__main__":
    unittest.main()
