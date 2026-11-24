import unittest
from unittest.mock import patch

import numpy as np

from q_learning import get_state, initialize_q_table, choose_action, update_q_value, train, evaluate
from q_learning import (get_stage5_state, initialize_sparse_q_table, get_sparse_q_values,
                        choose_sparse_action, update_sparse_q_value)
from q_learning import stage5_epsilon, train_stage5, evaluate_stage5
from warehouse_env import WarehouseEnv


class TestQLearning(unittest.TestCase):
    def test_state_extraction(self):
        for stage in (1, 2):
            with self.subTest(stage=stage):
                env = WarehouseEnv(stage=stage)
                obs, _ = env.reset()
                self.assertEqual(get_state(obs), (0, 0, 0))
                for _ in range(4):
                    obs, _, _, _, _ = env.step(3)
                state = get_state(obs)
                self.assertEqual(state, (0, 4, 1))
                self.assertTrue(all(type(value) is int for value in state))
                self.assertEqual(obs.shape, (212,))
                self.assertEqual(obs.dtype, np.float32)

    def test_q_table_initialization(self):
        table = initialize_q_table()
        self.assertEqual(table.shape, (10, 10, 2, 4))
        self.assertTrue(np.all(table == 0))
        other = initialize_q_table()
        table[0, 0, 0, 0] = 10
        self.assertEqual(other[0, 0, 0, 0], 0)
        self.assertEqual(table[0, 0, 1, 0], 0)

    def test_exploration_uses_all_four_actions(self):
        table = initialize_q_table()
        table[0, 0, 0, 3] = 100
        rng = np.random.default_rng(0)
        actions = [choose_action((0, 0, 0), table, rng, epsilon=1) for _ in range(100)]
        self.assertEqual(set(actions), {0, 1, 2, 3})
        self.assertTrue(all(type(action) is int for action in actions))

    def test_greedy_chooses_highest_value(self):
        table = initialize_q_table()
        table[0, 0, 0] = [-4, 2, 1, 0]
        rng = np.random.default_rng(0)
        for _ in range(20):
            self.assertEqual(choose_action((0, 0, 0), table, rng, epsilon=0), 1)

    def test_greedy_breaks_ties_randomly(self):
        table = initialize_q_table()
        rng = np.random.default_rng(0)
        actions = [choose_action((0, 0, 0), table, rng, epsilon=0) for _ in range(100)]
        self.assertEqual(set(actions), {0, 1, 2, 3})
        table[0, 0, 0] = [5, 0, 5, -1]
        actions = [choose_action((0, 0, 0), table, rng, epsilon=0) for _ in range(100)]
        self.assertEqual(set(actions), {0, 2})

    def test_action_sequences_are_reproducible(self):
        table = initialize_q_table()
        for epsilon in (0, 0.2, 1):
            with self.subTest(epsilon=epsilon):
                first_rng = np.random.default_rng(42)
                second_rng = np.random.default_rng(42)
                first = [choose_action((0, 0, 0), table, first_rng, epsilon) for _ in range(100)]
                second = [choose_action((0, 0, 0), table, second_rng, epsilon) for _ in range(100)]
                self.assertEqual(first, second)

    def test_q_update(self):
        table = initialize_q_table()
        state, next_state = (0, 0, 0), (0, 1, 0)
        table[state][3] = 2
        table[next_state] = [1, 4, 2, 0]
        value = update_q_value(table, state, 3, 1, next_state, False, alpha=0.5, gamma=0.9)
        # 2 + 0.5 * (1 + 0.9 * 4 - 2) = 3.3
        self.assertAlmostEqual(value, 3.3)
        self.assertAlmostEqual(table[state][3], 3.3)
        self.assertEqual(table[state][0], 0)
        np.testing.assert_array_equal(table[next_state], [1, 4, 2, 0])

    def test_delivery_has_no_future_value(self):
        table = initialize_q_table()
        state, next_state = (3, 4, 1), (4, 4, 0)
        table[state][1] = 5
        table[next_state] = 100
        value = update_q_value(table, state, 1, 20, next_state, terminated=True)
        self.assertAlmostEqual(value, 6.5)

    def test_timeout_still_bootstraps(self):
        table = initialize_q_table()
        state, next_state = (0, 0, 0), (0, 1, 0)
        table[state][3] = 2
        table[next_state][0] = 10
        value = update_q_value(table, state, 3, -1, next_state,
                               terminated=False, truncated=True)
        self.assertAlmostEqual(value, 2.69)

    def test_updates_work_with_both_stages(self):
        for stage in (1, 2):
            with self.subTest(stage=stage):
                table = initialize_q_table()
                env = WarehouseEnv(stage=stage)
                obs, _ = env.reset(seed=0)
                state = get_state(obs)
                obs, reward, terminated, truncated, _ = env.step(3)
                value = update_q_value(table, state, 3, reward, get_state(obs),
                                       terminated, truncated)
                self.assertAlmostEqual(value, -0.1)

    def test_invalid_parameters(self):
        table = initialize_q_table()
        state = (0, 0, 0)
        rng = np.random.default_rng(0)
        for epsilon in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                choose_action(state, table, rng, epsilon)
        for alpha, gamma in ((-0.1, 0.99), (0.1, 1.1)):
            with self.assertRaises(ValueError):
                update_q_value(table, state, 0, -2, state, False, alpha=alpha, gamma=gamma)


    def test_training_updates_values_and_ends_episodes(self):
        table, results = train(WarehouseEnv(), episodes=2, seed=0)
        self.assertTrue(np.any(table != 0))
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertTrue(result["terminated"] or result["truncated"])
            self.assertLessEqual(result["steps"], 200)

    def test_training_stops_at_delivery(self):
        route = [3] * 4 + [1] * 4
        # Give the terminal state a large value to catch accidental bootstrapping.
        table = initialize_q_table()
        table[4, 4, 0] = 100
        with patch("q_learning.initialize_q_table", return_value=table):
            with patch("q_learning.choose_action", side_effect=route):
                table, results = train(WarehouseEnv(), episodes=1)
        self.assertEqual(results, [{"delivered": True, "reward": 13, "steps": 8,
                                    "terminated": True, "truncated": False}])
        self.assertAlmostEqual(table[3, 4, 1, 1], 2)

    def test_training_bootstraps_on_timeout(self):
        env = WarehouseEnv()
        env.max_steps = 1
        table = initialize_q_table()
        table[0, 0, 0, 0] = 10
        with patch("q_learning.initialize_q_table", return_value=table):
            with patch("q_learning.choose_action", return_value=0):
                table, results = train(env, episodes=1, alpha=1, gamma=0.5)
        self.assertEqual(table[0, 0, 0, 0], 3)  # -2 + 0.5 * 10
        self.assertTrue(results[0]["truncated"])
        self.assertFalse(results[0]["terminated"])

    def test_evaluation_is_greedy_and_preserves_table(self):
        env = WarehouseEnv()
        table = initialize_q_table()
        obs, _ = env.reset()
        for action in [3] * 4 + [1] * 4:
            table[get_state(obs)][action] = 1
            obs, _, _, _, _ = env.step(action)
        before = table.copy()
        with patch("q_learning.choose_action", wraps=choose_action) as choose:
            results = evaluate(env, table, episodes=3, seed=42)
        self.assertTrue(all(call.kwargs["epsilon"] == 0 for call in choose.call_args_list))
        np.testing.assert_array_equal(table, before)
        self.assertEqual(results["success_rate"], 1)
        self.assertEqual(results["average_reward"], 13)
        self.assertEqual(results["average_steps"], 8)
        self.assertEqual(len(results["episodes"]), 3)

    def test_evaluation_metrics_include_timeouts(self):
        table = initialize_q_table()
        with patch("q_learning.choose_action", side_effect=[3] * 4 + [1] * 4 + [0] * 200):
            results = evaluate(WarehouseEnv(), table, episodes=2)
        self.assertEqual(results["success_rate"], 0.5)
        self.assertEqual(results["average_reward"], (13 - 400) / 2)
        self.assertEqual(results["average_steps"], (8 + 200) / 2)
        self.assertTrue(results["episodes"][1]["truncated"])

    def test_training_and_evaluation_are_reproducible(self):
        first_table, first_results = train(WarehouseEnv(), episodes=3, seed=7)
        second_table, second_results = train(WarehouseEnv(), episodes=3, seed=7)
        np.testing.assert_array_equal(first_table, second_table)
        self.assertEqual(first_results, second_results)
        tied_table = initialize_q_table()
        first = evaluate(WarehouseEnv(), tied_table, episodes=2, seed=42)
        second = evaluate(WarehouseEnv(), tied_table, episodes=2, seed=42)
        self.assertEqual(first, second)

    def test_loops_support_both_stages(self):
        # One-step episodes check compatibility without a training experiment.
        for stage in (1, 2):
            with self.subTest(stage=stage):
                env = WarehouseEnv(stage=stage)
                env.max_steps = 1
                table, training = train(env, episodes=1)
                evaluation = evaluate(env, table, episodes=1)
                self.assertEqual(training[0]["steps"], 1)
                self.assertTrue(training[0]["truncated"])
                self.assertEqual(evaluation["average_steps"], 1)
                self.assertEqual(evaluation["success_rate"], 0)

    def test_loops_reject_invalid_episode_counts(self):
        for episodes in (0, -1, 1.5, True):
            with self.subTest(episodes=episodes):
                with self.assertRaises(ValueError):
                    train(WarehouseEnv(), episodes=episodes)
                with self.assertRaises(ValueError):
                    evaluate(WarehouseEnv(), initialize_q_table(), episodes=episodes)


class TestSparseQLearning(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnv(stage=5)
        self.obs, _ = self.env.reset(seed=0)
        self.state = get_stage5_state(self.obs)
        self.table = initialize_sparse_q_table()

    def test_stage5_state_extraction(self):
        expected = (0, 0, *self.env.package_position, *self.env.delivery_position,
                    0, 100, ((5, 2, 4), (7, 7, 3)))
        self.assertEqual(self.state, expected)
        self.assertTrue(all(type(value) is int for value in self.state[:8]))
        self.assertIsInstance(hash(self.state), int)
        self.assertEqual(self.obs.shape, (212,))
        self.assertEqual(self.obs.dtype, np.float32)

    def test_exact_battery_and_goal_fields(self):
        for index in (0, 1, 2, 3, 4, 5, 6):
            with self.subTest(index=index):
                changed = self.obs.copy()
                changed[index] += 1
                self.assertNotEqual(get_stage5_state(changed), self.state)
        for battery in (0, 4, 96, 100):
            changed = self.obs.copy()
            changed[207] = battery
            self.assertEqual(get_stage5_state(changed)[7], battery)

    def test_obstacles_are_sorted_and_keep_directions(self):
        first, second = self.obs.copy(), self.obs.copy()
        first[107:207] = 0
        second[107:207] = 0
        obstacles = ((7, 3, 4), (5, 9, 3))
        for row, column, direction in obstacles:
            first[107 + row * 10 + column] = direction
        for row, column, direction in reversed(obstacles):
            second[107 + row * 10 + column] = direction
        self.assertEqual(get_stage5_state(first), get_stage5_state(second))
        self.assertEqual(get_stage5_state(first)[8], ((5, 9, 3), (7, 3, 4)))
        second[107 + 5 * 10 + 9] = 4
        self.assertNotEqual(get_stage5_state(first), get_stage5_state(second))

    def test_sparse_storage_starts_empty_and_creates_independent_values(self):
        self.assertEqual(self.table, {})
        missing = get_sparse_q_values(self.state, self.table)
        np.testing.assert_array_equal(missing, np.zeros(4))
        missing[0] = 10
        self.assertEqual(self.table, {})
        values = get_sparse_q_values(self.state, self.table, create=True)
        self.assertEqual(values.shape, (4,))
        np.testing.assert_array_equal(values, np.zeros(4))
        self.assertIs(values, get_sparse_q_values(self.state, self.table, create=True))
        next_obs, _, _, _, _ = self.env.step(3)
        next_state = get_stage5_state(next_obs)
        other = get_sparse_q_values(next_state, self.table, create=True)
        values[0] = 5
        self.assertEqual(other[0], 0)
        self.assertEqual(len(self.table), 2)

    def test_action_selection_does_not_add_or_change_entries(self):
        values = get_sparse_q_values(self.state, self.table, create=True)
        values[:] = [1, 4, 2, 0]
        before = values.copy()
        next_obs, _, _, _, _ = self.env.step(3)
        missing_state = get_stage5_state(next_obs)
        rng = np.random.default_rng(0)
        for _ in range(20):
            self.assertEqual(choose_sparse_action(self.state, self.table, rng, epsilon=0), 1)
            action = choose_sparse_action(missing_state, self.table, rng, epsilon=0)
            self.assertTrue(self.env.action_space.contains(action))
        self.assertEqual(set(self.table), {self.state})
        np.testing.assert_array_equal(values, before)

    def test_sparse_exploration_and_ties_are_reproducible(self):
        for epsilon in (0, 0.2, 1):
            with self.subTest(epsilon=epsilon):
                first_rng, second_rng = np.random.default_rng(42), np.random.default_rng(42)
                first = [choose_sparse_action(self.state, self.table, first_rng, epsilon)
                         for _ in range(100)]
                second = [choose_sparse_action(self.state, self.table, second_rng, epsilon)
                          for _ in range(100)]
                self.assertEqual(first, second)
                self.assertEqual(set(first), {0, 1, 2, 3})
        self.assertEqual(self.table, {})
        get_sparse_q_values(self.state, self.table, create=True)[:] = [5, -1, 5, 0]
        rng = np.random.default_rng(0)
        actions = [choose_sparse_action(self.state, self.table, rng, epsilon=0) for _ in range(100)]
        self.assertEqual(set(actions), {0, 2})

    def test_sparse_q_update(self):
        next_obs, _, _, _, _ = self.env.step(3)
        next_state = get_stage5_state(next_obs)
        get_sparse_q_values(self.state, self.table, create=True)[3] = 2
        get_sparse_q_values(next_state, self.table, create=True)[:] = [1, 4, 2, 0]
        value = update_sparse_q_value(self.table, self.state, 3, 1, next_state,
                                      False, alpha=0.5, gamma=0.9)
        self.assertAlmostEqual(value, 3.3)
        self.assertEqual(self.table[self.state][0], 0)
        np.testing.assert_array_equal(self.table[next_state], [1, 4, 2, 0])

    def test_updates_only_create_current_state_when_needed(self):
        next_obs, _, _, _, _ = self.env.step(3)
        next_state = get_stage5_state(next_obs)
        value = update_sparse_q_value(self.table, self.state, 3, -1, next_state, False)
        self.assertAlmostEqual(value, -0.1)
        self.assertEqual(set(self.table), {self.state})
        update_sparse_q_value(self.table, self.state, 3, -1, next_state, False)
        self.assertEqual(set(self.table), {self.state})
        update_sparse_q_value(self.table, next_state, 0, -2, self.state, False)
        self.assertEqual(len(self.table), 2)
        self.assertTrue(all(values.shape == (4,) for values in self.table.values()))

    def test_real_delivery_and_depletion_have_no_future_value(self):
        for outcome in ("delivery", "depletion"):
            with self.subTest(outcome=outcome):
                self.env.reset(seed=0)
                if outcome == "delivery":
                    self.env.forklift_position = (0, 1)
                    self.env.delivery_position = (0, 2)
                    self.env.carrying = True
                    action, expected_reward = 3, 20
                else:
                    self.env.battery = 4
                    action, expected_reward = 0, -202
                state = get_stage5_state(self.env._get_obs())
                obs, reward, terminated, truncated, info = self.env.step(action)
                next_state = get_stage5_state(obs)
                table = initialize_sparse_q_table()
                get_sparse_q_values(next_state, table, create=True)[:] = 100
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(reward, expected_reward)
                value = update_sparse_q_value(table, state, action, reward, next_state,
                                              terminated, truncated)
                self.assertAlmostEqual(value, 0.1 * expected_reward)

    def test_real_timeout_still_bootstraps(self):
        self.env.max_steps = 1
        obs, reward, terminated, truncated, _ = self.env.step(3)
        next_state = get_stage5_state(obs)
        get_sparse_q_values(self.state, self.table, create=True)[3] = 2
        get_sparse_q_values(next_state, self.table, create=True)[0] = 10
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        value = update_sparse_q_value(self.table, self.state, 3, reward, next_state,
                                      terminated, truncated)
        self.assertAlmostEqual(value, 2.69)

    def test_invalid_sparse_parameters(self):
        rng = np.random.default_rng(0)
        for epsilon in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                choose_sparse_action(self.state, self.table, rng, epsilon)
        for alpha, gamma in ((-0.1, 0.99), (0.1, 1.1)):
            with self.assertRaises(ValueError):
                update_sparse_q_value(self.table, self.state, 0, -2, self.state,
                                      False, alpha=alpha, gamma=gamma)
        self.assertEqual(self.table, {})


class TestStage5Loops(unittest.TestCase):
    def test_epsilon_schedule(self):
        values = [stage5_epsilon(step, decay_steps=10) for step in range(30)]
        self.assertEqual(values[0], 1)
        self.assertAlmostEqual(values[5], 0.525)
        self.assertAlmostEqual(values[10], 0.05)
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
        self.assertTrue(all(value >= 0.05 for value in values))

    def test_training_updates_table_and_counts_steps(self):
        with patch("q_learning.choose_sparse_action", wraps=choose_sparse_action) as choose:
            table, summary = train_stage5(episodes=3, seed=0, epsilon_decay_steps=10)
        self.assertTrue(any(np.any(values != 0) for values in table.values()))
        self.assertEqual(summary["q_table_states"], len(table))
        self.assertEqual(summary["environment_steps"], choose.call_count)
        self.assertEqual(summary["environment_steps"], sum(r["steps"] for r in summary["episodes"]))
        epsilons = [call.args[3] for call in choose.call_args_list]
        self.assertEqual(epsilons[0], 1)
        self.assertTrue(all(a >= b for a, b in zip(epsilons, epsilons[1:])))
        self.assertEqual(summary["final_epsilon"], 0.05)
        for record in summary["episodes"]:
            self.assertTrue(record["terminated"] or record["truncated"])
            self.assertLessEqual(record["steps"], 200)
        counts = [r["q_table_states"] for r in summary["episodes"]]
        self.assertEqual(counts, sorted(counts))

    def test_training_seeds_once_and_varies_layouts(self):
        env = WarehouseEnv(stage=5)
        original_reset = env.reset
        seeds, layouts = [], []

        def reset(*, seed=None):
            seeds.append(seed)
            result = original_reset(seed=seed)
            layouts.append(tuple(result[0][2:6]))
            return result

        with patch("q_learning.WarehouseEnv", return_value=env):
            with patch.object(env, "reset", side_effect=reset):
                train_stage5(episodes=4, seed=7)
        self.assertEqual(seeds, [7, None, None, None])
        self.assertGreater(len(set(layouts)), 1)

    def test_training_is_reproducible_and_seeds_can_differ(self):
        first, first_summary = train_stage5(episodes=3, seed=7)
        second, second_summary = train_stage5(episodes=3, seed=7)
        self.assertEqual(first_summary, second_summary)
        self.assertEqual(set(first), set(second))
        for state in first:
            np.testing.assert_array_equal(first[state], second[state])
        different, _ = train_stage5(episodes=3, seed=42)
        self.assertNotEqual(set(first), set(different))

    def test_training_and_evaluation_outcome_metrics(self):
        for training in (True, False):
            with self.subTest(training=training):
                env = WarehouseEnv(stage=5)
                original_reset = env.reset
                episode = 0

                def reset(*, seed=None):
                    nonlocal episode
                    original_reset(seed=seed)
                    env.package_position, env.delivery_position = (0, 1), (0, 2)
                    env.max_steps = 1 if episode == 2 else 200
                    episode += 1
                    return env._get_obs(), {"delivered": False, "battery_depleted": False}

                with patch("q_learning.WarehouseEnv", return_value=env):
                    with patch.object(env, "reset", side_effect=reset):
                        # Delivery in 2 moves, depletion in 25, then a 1-step timeout.
                        with patch("q_learning.choose_sparse_action", side_effect=[3, 3] + [0] * 26):
                            if training:
                                with patch("q_learning.update_sparse_q_value", wraps=update_sparse_q_value) as update:
                                    _, summary = train_stage5(episodes=3)
                                endings = [(call.args[5], call.args[6]) for call in update.call_args_list]
                                self.assertEqual(endings.count((True, False)), 2)
                                self.assertEqual(endings.count((False, True)), 1)
                            else:
                                summary = evaluate_stage5({}, [10000, 10001, 10002])
                self.assertEqual(summary["deliveries"], 1)
                self.assertEqual(summary["battery_failures"], 1)
                self.assertEqual(summary["timeouts"], 1)
                self.assertEqual(summary["environment_steps"], 28)
                self.assertAlmostEqual(summary["success_rate"], 1 / 3)
                self.assertAlmostEqual(summary["average_reward"], -233 / 3)
                self.assertAlmostEqual(summary["average_steps"], 28 / 3)
                self.assertEqual(summary["steps_per_successful_delivery"], 2)

    def test_charging_counts_arrivals_not_staying(self):
        for training in (True, False):
            with self.subTest(training=training):
                env = WarehouseEnv(stage=5)
                original_reset = env.reset

                def reset(*, seed=None):
                    original_reset(seed=seed)
                    env.package_position, env.delivery_position = (0, 1), (0, 2)
                    env.walls.add((4, 5))
                    env.max_steps = 11
                    return env._get_obs(), {"delivered": False, "battery_depleted": False}

                route = [1] * 4 + [3] * 4 + [3, 2, 3]
                with patch("q_learning.WarehouseEnv", return_value=env):
                    with patch.object(env, "reset", side_effect=reset):
                        with patch("q_learning.choose_sparse_action", side_effect=route):
                            if training:
                                _, summary = train_stage5(episodes=1)
                            else:
                                summary = evaluate_stage5({}, [10000])
                self.assertEqual(summary["charging_visits"], 2)
                self.assertEqual(summary["episodes"][0]["charging_visits"], 2)
                self.assertEqual(summary["environment_steps"], 11)
                self.assertEqual(summary["average_reward"], -12)
                self.assertEqual(summary["timeouts"], 1)

    def test_evaluation_is_read_only_greedy_and_counts_unseen_states(self):
        env = WarehouseEnv(stage=5)
        obs, _ = env.reset(seed=10000)
        state = get_stage5_state(obs)
        table = {state: np.array([0., 1., 2., 3.])}
        before = {key: values.copy() for key, values in table.items()}
        with patch("q_learning.choose_sparse_action", wraps=choose_sparse_action) as choose:
            summary = evaluate_stage5(table, [10000, 10001], seed=42)
        self.assertTrue(all(call.kwargs["epsilon"] == 0 for call in choose.call_args_list))
        self.assertEqual(set(table), set(before))
        np.testing.assert_array_equal(table[state], before[state])
        unseen = sum(call.args[0] not in table for call in choose.call_args_list)
        self.assertGreater(unseen, 0)
        self.assertLess(unseen, choose.call_count)
        self.assertAlmostEqual(summary["unseen_state_fraction"], unseen / choose.call_count)
        self.assertEqual(summary["evaluation_seeds"], (10000, 10001))

    def test_evaluation_seeds_and_ties_are_reproducible(self):
        first = evaluate_stage5({}, [10000, 10001], seed=42)
        second = evaluate_stage5({}, [10000, 10001], seed=42)
        self.assertEqual(first, second)
        self.assertEqual(first["unseen_state_fraction"], 1)
        self.assertEqual(first["q_table_states"], 0)

    def test_no_success_has_no_successful_step_average(self):
        with patch("q_learning.choose_sparse_action", return_value=0):
            summary = evaluate_stage5({}, [10000])
        self.assertEqual(summary["deliveries"], 0)
        self.assertEqual(summary["battery_failures"], 1)
        self.assertEqual(summary["average_steps"], 25)
        self.assertIsNone(summary["steps_per_successful_delivery"])

    def test_invalid_stage5_loop_settings(self):
        for episodes in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                train_stage5(episodes)
        for decay in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                train_stage5(1, epsilon_decay_steps=decay)
        with self.assertRaises(ValueError):
            train_stage5(1, alpha=-0.1)
        with self.assertRaises(ValueError):
            evaluate_stage5({}, [])


class TestStage5StepBudget(unittest.TestCase):
    def test_exact_budgets_and_partial_accounting(self):
        for budget in (1, 5, 25, 26, 51):
            with self.subTest(budget=budget):
                env = WarehouseEnv(stage=5)
                with patch("q_learning.WarehouseEnv", return_value=env):
                    with patch.object(env, "step", wraps=env.step) as step:
                        with patch("q_learning.choose_sparse_action", return_value=0):
                            _, summary = train_stage5(max_environment_steps=budget)
                self.assertEqual(step.call_count, budget)
                self.assertEqual(summary["environment_steps"], budget)
                self.assertEqual(summary["requested_environment_steps"], budget)
                self.assertEqual(summary["stop_reason"], "step_budget")
                self.assertEqual(summary["completed_episodes"], budget // 25)
                self.assertEqual(summary["partial_episodes"], int(budget % 25 != 0))
                self.assertEqual(summary["battery_failures"], budget // 25)
                self.assertEqual(summary["deliveries"], 0)
                self.assertEqual(summary["timeouts"], 0)
                self.assertEqual(sum(r["steps"] for r in summary["episodes"]), budget)
                if budget % 25:
                    partial = summary["episodes"][-1]
                    self.assertTrue(partial["partial"])
                    self.assertFalse(partial["terminated"])
                    self.assertFalse(partial["truncated"])
                    self.assertFalse(partial["delivered"])
                    self.assertFalse(partial["battery_depleted"])
                    self.assertEqual(partial["steps"], budget % 25)
                if budget < 25:
                    self.assertIsNone(summary["success_rate"])
                    self.assertIsNone(summary["average_reward"])
                    self.assertIsNone(summary["average_steps"])
                else:
                    self.assertEqual(summary["average_steps"], 25)
                    self.assertEqual(summary["average_reward"], -250)

    def test_partial_last_update_still_bootstraps(self):
        env = WarehouseEnv(stage=5)
        obs, _ = env.reset(seed=0)
        state = get_stage5_state(obs)
        obs, _, _, _, _ = env.step(0)
        next_state = get_stage5_state(obs)
        table = {next_state: np.full(4, 10.)}
        with patch("q_learning.WarehouseEnv", return_value=env):
            with patch("q_learning.initialize_sparse_q_table", return_value=table):
                with patch("q_learning.choose_sparse_action", return_value=0):
                    _, summary = train_stage5(max_environment_steps=1)
        self.assertAlmostEqual(table[state][0], 0.79)
        self.assertTrue(summary["episodes"][0]["partial"])
        # The environment itself is still active after the training cutoff.
        self.assertFalse(env.step(3)[2])

    def test_delivery_on_budget_boundary_is_complete(self):
        env = WarehouseEnv(stage=5)
        original_reset = env.reset

        def reset(*, seed=None):
            original_reset(seed=seed)
            env.package_position, env.delivery_position = (0, 1), (0, 2)
            return env._get_obs(), {"delivered": False, "battery_depleted": False}

        with patch("q_learning.WarehouseEnv", return_value=env):
            with patch.object(env, "reset", side_effect=reset):
                with patch("q_learning.choose_sparse_action", return_value=3):
                    _, summary = train_stage5(max_environment_steps=2)
        self.assertEqual(summary["environment_steps"], 2)
        self.assertEqual(summary["deliveries"], 1)
        self.assertEqual(summary["partial_episodes"], 0)
        self.assertEqual(summary["success_rate"], 1)
        self.assertEqual(summary["average_reward"], 19)

    def test_timeout_on_budget_boundary_is_complete(self):
        env = WarehouseEnv(stage=5)
        env.max_steps = 2
        with patch("q_learning.WarehouseEnv", return_value=env):
            with patch("q_learning.choose_sparse_action", return_value=0):
                _, summary = train_stage5(max_environment_steps=2)
        self.assertEqual(summary["timeouts"], 1)
        self.assertEqual(summary["partial_episodes"], 0)
        self.assertTrue(summary["episodes"][0]["truncated"])

    def test_episode_mode_and_epsilon_updates_are_preserved(self):
        with patch("q_learning.choose_sparse_action", return_value=0):
            episode_table, episodes = train_stage5(episodes=2, seed=7)
            budget_table, budget = train_stage5(max_environment_steps=50, seed=7)
        self.assertEqual(episodes["episodes"], budget["episodes"])
        self.assertEqual(set(episode_table), set(budget_table))
        for state in episode_table:
            np.testing.assert_array_equal(episode_table[state], budget_table[state])
        self.assertEqual(episodes["stop_reason"], "episode_limit")
        with patch("q_learning.choose_sparse_action", wraps=choose_sparse_action) as choose:
            _, summary = train_stage5(max_environment_steps=15, epsilon_decay_steps=10)
        expected = [stage5_epsilon(step, 10) for step in range(15)]
        self.assertEqual([call.args[3] for call in choose.call_args_list], expected)
        self.assertEqual(summary["final_epsilon"], 0.05)

    def test_budget_reproducibility_and_read_only_evaluation(self):
        first, first_summary = train_stage5(max_environment_steps=36, seed=7)
        second, second_summary = train_stage5(max_environment_steps=36, seed=7)
        self.assertEqual(first_summary, second_summary)
        self.assertEqual(set(first), set(second))
        for state in first:
            np.testing.assert_array_equal(first[state], second[state])
        before = {key: values.copy() for key, values in first.items()}
        evaluate_stage5(first, [10000, 10001], seed=0)
        self.assertEqual(set(first), set(before))
        for state in first:
            np.testing.assert_array_equal(first[state], before[state])

    def test_invalid_budget_settings(self):
        for budget in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                train_stage5(max_environment_steps=budget)
        with self.assertRaises(ValueError):
            train_stage5(episodes=1, max_environment_steps=5)
        with self.assertRaises(ValueError):
            train_stage5()

    def test_fixed_step_runner_saves_separate_short_runs(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        import tempfile

        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, str(root / "run_q_learning_experiment.py"),
                       "--steps", "3", "--seeds", "0", "--evaluation-episodes", "1",
                       "--output-root", directory]
            for _ in range(2):
                subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
            folders = list(Path(directory).iterdir())
            self.assertEqual(len(folders), 2)
            for folder in folders:
                settings = json.loads((folder / "settings.json").read_text())
                self.assertEqual(settings["settings"]["training_step_budget"], 3)
                self.assertEqual(settings["settings"]["epsilon_decay_steps"], 20000)
                self.assertEqual(settings["settings"]["rewards"], {
                    "movement": -1, "blocked": -2, "delivery": 20,
                    "battery_failure_additional_penalty": -200})
                environment = settings["settings"]["environment"]
                self.assertEqual(environment["battery_capacity"], 100)
                self.assertEqual(environment["battery_cost_per_action"], 4)
                self.assertEqual(environment["charging_station"], [4, 4])
                self.assertTrue(environment["delivery_and_charging_before_depletion"])
                result = json.loads((folder / "seed_0.json").read_text())
                from run_q_learning_experiment import load_q_table, table_fingerprint
                restored = load_q_table(folder / result["q_table_file"])
                self.assertTrue(result["q_table_reload_verified"])
                self.assertEqual(table_fingerprint(restored)[1], result["q_table_sha256"])
                self.assertEqual(result["training"]["environment_steps"], 3)
                self.assertEqual(result["training"]["partial_episodes"], 1)
                self.assertIsNone(result["training"]["success_rate"])
                self.assertTrue(result["evaluation_table_unchanged"])
                summary = json.loads((folder / "summary.json").read_text())
                self.assertEqual(summary["status"], "complete")
                self.assertEqual(summary["total_training_environment_steps"], 3)

    def test_q_table_round_trip_preserves_exact_values_and_order(self):
        from pathlib import Path
        import tempfile
        from run_q_learning_experiment import save_q_table, load_q_table, table_fingerprint

        table = {
            (7, 6, 7, 6, 5, 4, 1, 48, ((5, 3, 3), (7, 8, 4))):
                np.array([0.1, -201.0, np.nextafter(2.0, 3.0), -0.0]),
            (0, 0, 7, 6, 5, 4, 0, 100, ((5, 2, 4), (7, 7, 3))):
                np.array([-7.253310654179753, 0.0, 2.0, -202.0]),
        }
        before = table_fingerprint(table)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.json"
            save_q_table(path, table)
            restored = load_q_table(path)
            self.assertEqual(list(restored), list(table))
            for state in table:
                np.testing.assert_array_equal(restored[state], table[state])
                self.assertEqual(restored[state].dtype, np.float64)
            self.assertEqual(table_fingerprint(restored), before)
            self.assertEqual(table_fingerprint(table), before)
            second = Path(directory) / "second.json"
            save_q_table(second, restored)
            self.assertEqual(path.read_bytes(), second.read_bytes())

    def test_empty_q_table_round_trip(self):
        from pathlib import Path
        import tempfile
        from run_q_learning_experiment import save_q_table, load_q_table

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "table.json"
            save_q_table(path, {})
            self.assertEqual(load_q_table(path), {})

    def test_q_table_reload_mismatch_is_rejected(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from run_q_learning_experiment import save_q_table

        state = (0, 0, 7, 6, 5, 4, 0, 100, ((5, 2, 4), (7, 7, 3)))
        with tempfile.TemporaryDirectory() as directory:
            with patch("run_q_learning_experiment.load_q_table",
                       return_value={state: np.ones(4)}):
                with self.assertRaisesRegex(RuntimeError, "same states and values"):
                    save_q_table(Path(directory) / "table.json", {state: np.zeros(4)})

    def test_runner_works_without_local_pilot_script(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        root = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            for name in ("q_learning.py", "warehouse_env.py", "run_q_learning_experiment.py"):
                (snapshot / name).write_bytes((root / name).read_bytes())
            self.assertFalse((snapshot / "run_q_learning_pilot.py").exists())
            # Supply only Git metadata; execute the real standalone runner.
            command = [sys.executable, "-c",
                       "from unittest.mock import patch; "
                       "import run_q_learning_experiment as runner; "
                       "metadata = [" + repr(subprocess.check_output(
                           ["git", "rev-parse", "HEAD"], cwd=root, text=True)) + ", '']; "
                       "\nwith patch.object(runner.subprocess, 'check_output', side_effect=metadata): "
                       "runner.main()",
                       "--steps", "3", "--seeds", "0", "--evaluation-episodes", "1"]
            subprocess.run(command, cwd=snapshot, check=True, capture_output=True, text=True)
            result_folder = next((snapshot / "runs").iterdir())
            settings = json.loads((result_folder / "settings.json").read_text())
            self.assertNotIn("run_q_learning_pilot.py", settings["source_sha256"])
            summary = json.loads((result_folder / "summary.json").read_text())
            self.assertEqual(summary["total_training_environment_steps"], 3)


if __name__ == "__main__":
    unittest.main()
