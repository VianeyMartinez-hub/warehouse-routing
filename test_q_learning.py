import unittest
from unittest.mock import patch

import numpy as np

from q_learning import get_state, initialize_q_table, choose_action, update_q_value, train, evaluate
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


if __name__ == "__main__":
    unittest.main()
