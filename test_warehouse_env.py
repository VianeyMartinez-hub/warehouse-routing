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


def find_moving_obstacle_route(env):
    # Search the actual rules, including patrols and battery when enabled.
    start = (env.forklift_position, env.carrying, env.battery,
             tuple((item["position"], item["direction"]) for item in env.moving_obstacles))
    queue = deque([(start, [])])
    best_battery = {(start[0], start[1], start[3]): start[2]}
    while queue:
        (position, carrying, battery, obstacles), actions = queue.popleft()
        for action in range(4):
            env.forklift_position = position
            env.carrying = carrying
            env.battery = battery
            env.battery_depleted = False
            env.delivered = False
            env.step_count = len(actions)
            env.moving_obstacles = [{"position": cell, "direction": direction}
                                    for cell, direction in obstacles]
            _, _, terminated, truncated, info = env.step(action)
            route = actions + [action]
            if info["delivered"]:
                return route
            state = (env.forklift_position, env.carrying, env.battery,
                     tuple((item["position"], item["direction"]) for item in env.moving_obstacles))
            key = (state[0], state[1], state[3])
            # A longer route to the same state only helps if it has more battery.
            if not terminated and not truncated and env.battery > best_battery.get(key, -1):
                best_battery[key] = env.battery
                queue.append((state, route))
    raise AssertionError("No delivery route found within the episode limit.")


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
        for stage in (0, 6):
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


    def test_stage4_initial_obstacles_and_map(self):
        env = WarehouseEnv(stage=4)
        for seed in range(20):
            obs, _ = env.reset(seed=seed)
            self.assertEqual(env.moving_obstacles, [
                {"position": (5, 2), "direction": 1},
                {"position": (7, 7), "direction": -1},
            ])
            expected = np.zeros((10, 10))
            expected[5, 2], expected[7, 7] = 4, 3
            np.testing.assert_array_equal(obs[107:207].reshape(10, 10), expected)
            self.assertEqual(env.walls, {(2, 3), (2, 4), (2, 5)})
            self.assertEqual(env.forklift_position, (0, 0))
            self.assertNotEqual(env.package_position, env.delivery_position)
            for position in (env.package_position, env.delivery_position):
                self.assertNotIn(position, env.walls | {(0, 0), (5, 2), (7, 7)})
            self.assertEqual(obs.shape, (212,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(env.observation_space.contains(obs))


    def test_stage4_obstacles_move_after_blocked_action(self):
        env = WarehouseEnv(stage=4)
        env.reset(seed=0)
        obs, reward, terminated, truncated, _ = env.step(0)
        self.assertEqual(reward, -2)
        self.assertEqual(env.step_count, 1)
        self.assertEqual(env.moving_obstacles[0]["position"], (5, 3))
        self.assertEqual(env.moving_obstacles[1]["position"], (7, 6))
        expected = np.zeros((10, 10))
        expected[5, 3], expected[7, 6] = 4, 3
        np.testing.assert_array_equal(obs[107:207].reshape(10, 10), expected)
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_stage4_boundary_and_wall_reversal(self):
        for position, direction, wall, expected in (
                ((5, 9), 1, None, (5, 8)),
                ((5, 0), -1, None, (5, 1)),
                ((5, 2), 1, (5, 3), (5, 1))):
            with self.subTest(position=position, wall=wall):
                env = WarehouseEnv(stage=4)
                env.moving_obstacles[0] = {"position": position, "direction": direction}
                if wall is not None:
                    env.walls.add(wall)
                obs, _, _, _, _ = env.step(0)
                obstacle = env.moving_obstacles[0]
                self.assertEqual(obstacle["position"], expected)
                self.assertEqual(obstacle["direction"], -direction)
                self.assertEqual(obs[107 + expected[0] * 10 + expected[1]],
                                 4 if -direction == 1 else 3)

    def test_stage4_forklift_cannot_enter_obstacle(self):
        env = WarehouseEnv(stage=4)
        env.forklift_position = (4, 2)
        obs, reward, terminated, truncated, _ = env.step(1)
        self.assertEqual(env.forklift_position, (4, 2))
        np.testing.assert_array_equal(obs[:2], [4, 2])
        self.assertEqual(reward, -2)
        self.assertEqual(env.step_count, 1)
        self.assertEqual(env.moving_obstacles[0]["position"], (5, 3))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_stage4_obstacles_avoid_forklift_after_its_move(self):
        env = WarehouseEnv(stage=4)
        env.forklift_position = (4, 3)
        _, reward, _, _, _ = env.step(1)
        self.assertEqual(reward, -1)
        self.assertEqual(env.forklift_position, (5, 3))
        self.assertEqual(env.moving_obstacles[0], {"position": (5, 1), "direction": -1})

    def test_stage4_reversed_move_cannot_hit_forklift(self):
        for position, direction, forklift, wall in (
                ((5, 9), 1, (5, 8), None),
                ((5, 2), 1, (5, 1), (5, 3)),
                ((5, 2), 1, (5, 3), (5, 1))):
            with self.subTest(position=position, forklift=forklift):
                env = WarehouseEnv(stage=4)
                env.moving_obstacles[0] = {"position": position, "direction": direction}
                env.forklift_position = forklift
                if wall is not None:
                    env.walls.add(wall)
                # The forklift's blocked action leaves it in the obstacle's path.
                action = 3 if forklift == (5, 1) or forklift == (5, 8) else 2
                env.step(action)
                self.assertEqual(env.forklift_position, forklift)
                self.assertEqual(env.moving_obstacles[0]["position"], position)
                self.assertNotEqual(position, env.forklift_position)

    def test_stage4_obstacles_can_occupy_goals(self):
        env = WarehouseEnv(stage=4)
        env.package_position, env.delivery_position = (5, 3), (7, 6)
        obs, reward, terminated, truncated, info = env.step(0)
        self.assertEqual(env.moving_obstacles[0]["position"], env.package_position)
        self.assertEqual(env.moving_obstacles[1]["position"], env.delivery_position)
        np.testing.assert_array_equal(obs[2:6], [5, 3, 7, 6])
        self.assertFalse(env.carrying)
        self.assertFalse(terminated)
        env.step(0)
        self.assertEqual(env.moving_obstacles[0]["position"], (5, 4))
        self.assertEqual(env.moving_obstacles[1]["position"], (7, 5))

    def test_stage4_seeded_resets_and_action_sequences(self):
        first, second = WarehouseEnv(stage=4), WarehouseEnv(stage=4)
        first_obs, _ = first.reset(seed=42)
        second_obs, _ = second.reset(seed=42)
        np.testing.assert_array_equal(first_obs, second_obs)
        for action in [0, 3, 1, 2] * 10:
            left, right = first.step(action), second.step(action)
            np.testing.assert_array_equal(left[0], right[0])
            self.assertEqual(left[1:], right[1:])
            for obstacle in first.moving_obstacles:
                self.assertNotEqual(obstacle["position"], first.forklift_position)
            self.assertTrue(first.observation_space.contains(left[0]))
        first_obs, _ = first.reset()
        second_obs, _ = second.reset()
        np.testing.assert_array_equal(first_obs, second_obs)
        self.assertEqual(first.moving_obstacles[0]["position"], (5, 2))
        self.assertEqual(first.step_count, 0)

    def test_stage4_delivery_stops_obstacles_even_on_step_200(self):
        for step_count in (0, 199):
            with self.subTest(step_count=step_count):
                env = WarehouseEnv(stage=4)
                env.package_position, env.delivery_position = (0, 1), (0, 2)
                obs, reward, terminated, _, _ = env.step(3)
                self.assertTrue(env.carrying)
                self.assertEqual(obs[6], 1)
                self.assertEqual(reward, -1)
                self.assertFalse(terminated)
                before = [obstacle.copy() for obstacle in env.moving_obstacles]
                env.step_count = step_count
                obs, reward, terminated, truncated, info = env.step(3)
                self.assertEqual(reward, 20)
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info, {"delivered": True})
                self.assertEqual(env.moving_obstacles, before)
                self.assertEqual(obs[6], 0)
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    env.step(0)

    def test_stage4_timeout(self):
        env = WarehouseEnv(stage=4)
        for step in range(1, 201):
            obs, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, -2)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 200)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(info, {"delivered": False})
            for obstacle in env.moving_obstacles:
                self.assertNotEqual(obstacle["position"], env.forklift_position)
        self.assertEqual(env.step_count, 200)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(3)


    def test_stage4_delivery_reachable_across_seeds(self):
        env = WarehouseEnv(stage=4)
        for seed in (0, 7, 19, 42, 4320):
            with self.subTest(seed=seed):
                env.reset(seed=seed)
                route = find_moving_obstacle_route(env)
                self.assertLessEqual(len(route), 200)
                initial, _ = env.reset(seed=seed)
                total_reward = 0
                for index, action in enumerate(route):
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    self.assertEqual(terminated, index == len(route) - 1)
                    self.assertFalse(truncated)
                    self.assertTrue(env.observation_space.contains(obs))
                    np.testing.assert_array_equal(obs[2:6], initial[2:6])
                    for obstacle in env.moving_obstacles:
                        self.assertNotEqual(obstacle["position"], env.forklift_position)
                self.assertEqual(reward, 20)
                self.assertEqual(info, {"delivered": True})
                self.assertEqual(env.forklift_position, env.delivery_position)


    def test_stage5_initial_state_and_goals(self):
        env = WarehouseEnv(stage=5)
        for seed in range(50):
            obs, info = env.reset(seed=seed)
            self.assertEqual(env.battery, 100)
            self.assertFalse(env.battery_depleted)
            self.assertEqual(env.charging_station, (4, 4))
            self.assertEqual(env.forklift_position, (0, 0))
            self.assertEqual(env.walls, {(2, 3), (2, 4), (2, 5)})
            self.assertEqual(env.moving_obstacles, [
                {"position": (5, 2), "direction": 1},
                {"position": (7, 7), "direction": -1},
            ])
            for position in (env.package_position, env.delivery_position):
                self.assertNotIn(position, env.walls | {(0, 0), (4, 4), (5, 2), (7, 7)})
            self.assertNotEqual(env.package_position, env.delivery_position)
            np.testing.assert_array_equal(obs[207:], [100, 1, 4, 4, 1])
            self.assertEqual(obs.shape, (212,))
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(info, {"delivered": False, "battery_depleted": False})


    def test_stage5_action_costs(self):
        for action, position, reward in ((3, (0, 1), -1), (0, (0, 0), -2)):
            with self.subTest(action=action):
                env = WarehouseEnv(stage=5)
                env.reset(seed=0)
                obs, actual_reward, terminated, truncated, info = env.step(action)
                self.assertEqual(env.forklift_position, position)
                self.assertEqual(actual_reward, reward)
                self.assertEqual(env.battery, 96)
                self.assertEqual(obs[207], 96)
                self.assertEqual(env.step_count, 1)
                self.assertFalse(terminated)
                self.assertFalse(truncated)
                self.assertFalse(info["battery_depleted"])
                self.assertEqual(env.moving_obstacles[0]["position"], (5, 3))
        env = WarehouseEnv(stage=5)
        env.forklift_position = (4, 2)
        _, reward, _, _, _ = env.step(1)
        self.assertEqual(reward, -2)
        self.assertEqual(env.battery, 96)

    def test_stage5_charging_on_arrival_and_while_carrying(self):
        for carrying in (False, True):
            for battery in (4, 40):
                with self.subTest(carrying=carrying, battery=battery):
                    env = WarehouseEnv(stage=5)
                    env.forklift_position = (4, 3)
                    env.carrying = carrying
                    env.battery = battery
                    obs, reward, terminated, truncated, info = env.step(3)
                    self.assertEqual(env.forklift_position, (4, 4))
                    self.assertEqual(env.battery, 100)
                    self.assertEqual(obs[207], 100)
                    self.assertEqual(env.carrying, carrying)
                    self.assertEqual(reward, -1)
                    self.assertFalse(terminated)
                    self.assertFalse(truncated)
                    self.assertFalse(info["battery_depleted"])
                    self.assertEqual(env.moving_obstacles[0]["position"], (5, 3))

    def test_stage5_charging_while_already_on_station(self):
        env = WarehouseEnv(stage=5)
        env.forklift_position = (4, 4)
        env.battery = 4
        # Block a move so the forklift stays on the charger.
        env.moving_obstacles[0] = {"position": (5, 4), "direction": 1}
        obs, reward, terminated, truncated, info = env.step(1)
        self.assertEqual(env.forklift_position, (4, 4))
        self.assertEqual(env.battery, 100)
        self.assertEqual(reward, -2)
        self.assertEqual(env.step_count, 1)
        self.assertFalse(terminated)
        self.assertFalse(info["battery_depleted"])

    def test_stage5_delivery_on_last_battery_units(self):
        for step_count in (0, 199):
            with self.subTest(step_count=step_count):
                env = WarehouseEnv(stage=5)
                env.forklift_position = (0, 1)
                env.package_position, env.delivery_position = (0, 1), (0, 2)
                env.carrying = True
                env.battery = 4
                env.step_count = step_count
                before = [item.copy() for item in env.moving_obstacles]
                obs, reward, terminated, truncated, info = env.step(3)
                self.assertEqual(reward, 20)
                self.assertEqual(obs[207], 0)
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(info, {"delivered": True, "battery_depleted": False})
                self.assertEqual(env.moving_obstacles, before)
                with self.assertRaisesRegex(RuntimeError, "reset"):
                    env.step(3)

    def test_stage5_depletion_and_reset(self):
        env = WarehouseEnv(stage=5)
        initial, _ = env.reset(seed=0)
        total_reward = 0
        for step in range(1, 26):
            before = [item.copy() for item in env.moving_obstacles]
            obs, reward, terminated, truncated, info = env.step(0)
            self.assertEqual(reward, -202 if step == 25 else -2)
            total_reward += reward
            self.assertEqual(obs[207], 100 - 4 * step)
            self.assertEqual(terminated, step == 25)
            self.assertFalse(truncated)
            self.assertEqual(info, {"delivered": False, "battery_depleted": step == 25})
        self.assertEqual(env.moving_obstacles, before)
        self.assertEqual(env.step_count, 25)
        self.assertEqual(total_reward, -250)
        for action in range(4):
            with self.assertRaisesRegex(RuntimeError, "reset"):
                env.step(action)
        self.assertEqual(env.battery, 0)
        self.assertEqual(env.step_count, 25)
        self.assertEqual(env.moving_obstacles, before)
        obs, info = env.reset(seed=0)
        np.testing.assert_array_equal(obs, initial)
        self.assertEqual(env.step_count, 0)
        self.assertEqual(info, {"delivered": False, "battery_depleted": False})
        self.assertFalse(env.step(3)[2])

    def test_stage5_valid_move_depletion_and_timeout_priority(self):
        env = WarehouseEnv(stage=5)
        env.reset(seed=0)
        env.battery = 4
        env.step_count = 199
        before = [item.copy() for item in env.moving_obstacles]
        _, reward, terminated, truncated, info = env.step(3)
        self.assertEqual(env.forklift_position, (0, 1))
        self.assertEqual(reward, -201)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(info, {"delivered": False, "battery_depleted": True})
        self.assertEqual(env.moving_obstacles, before)

    def test_stage5_timeout_without_depletion_penalty(self):
        env = WarehouseEnv(stage=5)
        env.reset(seed=0)
        env.battery = 8
        env.step_count = 199
        _, reward, terminated, truncated, info = env.step(3)
        self.assertEqual(reward, -1)
        self.assertEqual(env.battery, 4)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info, {"delivered": False, "battery_depleted": False})

    def test_stage5_timeout_with_charging(self):
        env = WarehouseEnv(stage=5)
        env.package_position, env.delivery_position = (0, 1), (0, 2)
        env.forklift_position = (4, 4)
        # A blocked wall move keeps the forklift on the charger for this limit test.
        env.walls.add((4, 5))
        for step in range(1, 201):
            obs, reward, terminated, truncated, info = env.step(3)
            self.assertEqual(reward, -2)
            self.assertEqual(env.battery, 100)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 200)
            self.assertEqual(info, {"delivered": False, "battery_depleted": False})
        with self.assertRaisesRegex(RuntimeError, "reset"):
            env.step(3)

    def test_stage5_seeded_sequences(self):
        first, second = WarehouseEnv(stage=5), WarehouseEnv(stage=5)
        left, _ = first.reset(seed=42)
        right, _ = second.reset(seed=42)
        np.testing.assert_array_equal(left, right)
        for action in (0, 3, 1, 2) * 4:
            left, right = first.step(action), second.step(action)
            np.testing.assert_array_equal(left[0], right[0])
            self.assertEqual(left[1:], right[1:])
        left, _ = first.reset()
        right, _ = second.reset()
        np.testing.assert_array_equal(left, right)


    def test_stage5_battery_aware_delivery_routes(self):
        env = WarehouseEnv(stage=5)
        for seed in (0, 7, 19, 21, 42, 4320):
            with self.subTest(seed=seed):
                env.reset(seed=seed)
                route = find_moving_obstacle_route(env)
                self.assertLessEqual(len(route), 200)
                initial, _ = env.reset(seed=seed)
                charges = 0
                for step, action in enumerate(route, start=1):
                    previous_battery = env.battery
                    obs, reward, terminated, truncated, info = env.step(action)
                    if env.forklift_position == env.charging_station:
                        self.assertEqual(env.battery, 100)
                        charges += env.battery > previous_battery
                    else:
                        self.assertEqual(env.battery, previous_battery - 4)
                    self.assertEqual(terminated, step == len(route))
                    self.assertFalse(truncated)
                    self.assertFalse(info["battery_depleted"])
                    self.assertTrue(env.observation_space.contains(obs))
                    np.testing.assert_array_equal(obs[2:6], initial[2:6])
                    for obstacle in env.moving_obstacles:
                        self.assertNotEqual(obstacle["position"], env.forklift_position)
                self.assertEqual(reward, 20)
                self.assertTrue(info["delivered"])
                if seed == 21:
                    self.assertGreater(len(route), 25)
                    self.assertGreater(charges, 0)


if __name__ == "__main__":
    unittest.main()
