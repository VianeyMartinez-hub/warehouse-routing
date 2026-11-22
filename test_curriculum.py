import os
import tempfile
import unittest

import numpy as np
import torch

from curriculum import Curriculum
from warehouse_env import WarehouseEnv
from wrappers import GoalDirection, PotentialShaping, ScaleObservation


class TestCurriculum(unittest.TestCase):

    def test_starts_on_first_stage(self):
        curriculum = Curriculum()
        self.assertEqual(curriculum.stage, 1)
        self.assertFalse(curriculum.is_final_stage)

    def test_promotes_after_mastery(self):
        curriculum = Curriculum(window=10, threshold=0.9, min_episodes=10, max_episodes=50)
        reasons = [curriculum.record(10, 8, True, episode) for episode in range(1, 11)]
        self.assertEqual(reasons[:9], [None] * 9)
        self.assertEqual(reasons[9], "mastered")
        self.assertEqual(curriculum.stage, 2)
        self.assertEqual(curriculum.history[0]["stage"], 1)
        self.assertEqual(curriculum.history[0]["episodes"], 10)

    def test_new_stage_starts_with_empty_window(self):
        curriculum = Curriculum(window=10, threshold=0.9, min_episodes=10, max_episodes=50)
        for episode in range(1, 11):
            curriculum.record(10, 8, True, episode)
        self.assertEqual(curriculum.success_rate(), 0.0)
        self.assertEqual(curriculum.episodes_on_stage, 0)

    def test_does_not_promote_below_threshold(self):
        curriculum = Curriculum(window=10, threshold=0.9, min_episodes=10, max_episodes=50)
        for episode in range(1, 21):
            self.assertIsNone(curriculum.record(-200, 200, episode % 2 == 0, episode))
        self.assertEqual(curriculum.stage, 1)

    def test_promotes_on_budget(self):
        curriculum = Curriculum(window=10, threshold=0.9, min_episodes=10, max_episodes=15)
        reasons = [curriculum.record(-200, 200, False, episode) for episode in range(1, 16)]
        self.assertEqual(reasons[-1], "budget")
        self.assertEqual(curriculum.stage, 2)

    def test_final_stage_never_promotes(self):
        curriculum = Curriculum(stages=(5,), window=10, min_episodes=10, max_episodes=10)
        for episode in range(1, 31):
            self.assertIsNone(curriculum.record(10, 8, True, episode))
        self.assertEqual(curriculum.stage, 5)
        self.assertEqual(curriculum.history, [])

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            Curriculum(stages=())
        with self.assertRaises(ValueError):
            Curriculum(window=100, min_episodes=50)
        with self.assertRaises(ValueError):
            Curriculum(min_episodes=200, max_episodes=100)
        with self.assertRaises(ValueError):
            Curriculum(threshold=1.5)


class TestPotentialShaping(unittest.TestCase):

    def test_moving_closer_earns_bonus(self):
        env = PotentialShaping(WarehouseEnv(stage=1), gamma=0.99)
        env.reset(seed=0)
        _, reward, _, _, info = env.step(3)  # right: (0,0) -> (0,1), package at (0,4)
        self.assertEqual(info["env_reward"], -1.0)
        self.assertAlmostEqual(info["shaping_bonus"], 0.99 * -3 - (-4))
        self.assertAlmostEqual(reward, -1.0 + info["shaping_bonus"])

    def test_moving_away_is_penalized(self):
        env = PotentialShaping(WarehouseEnv(stage=1), gamma=0.99)
        env.reset(seed=0)
        env.step(3)
        _, _, _, _, info = env.step(2)  # back left, away from the package
        self.assertLess(info["shaping_bonus"], 0)

    def test_weight_zero_keeps_env_reward(self):
        env = PotentialShaping(WarehouseEnv(stage=2), weight=0.0)
        env.reset(seed=0)
        for action in (3, 1, 2, 0):
            _, reward, _, _, info = env.step(action)
            self.assertEqual(reward, info["env_reward"])

    def test_delivery_terminal_has_zero_next_potential(self):
        env = PotentialShaping(WarehouseEnv(stage=1), gamma=0.99)
        env.reset(seed=0)
        for action in (3, 3, 3, 3, 1, 1, 1):
            env.step(action)
        _, reward, terminated, _, info = env.step(1)  # deliver at (4,4)
        self.assertTrue(terminated)
        self.assertEqual(info["env_reward"], 20.0)
        # Was 1 step from delivery: bonus = 0.99 * 0 - (-1) = +1.
        self.assertAlmostEqual(info["shaping_bonus"], 1.0)

    def test_shaping_uses_raw_coordinates_inside_scaling(self):
        env = ScaleObservation(PotentialShaping(WarehouseEnv(stage=1), gamma=0.99))
        obs, _ = env.reset(seed=0)
        self.assertLessEqual(obs.max(), 1.0)
        _, _, _, _, info = env.step(3)
        self.assertAlmostEqual(info["shaping_bonus"], 0.99 * -3 - (-4))

    def test_negative_weight_rejected(self):
        with self.assertRaises(ValueError):
            PotentialShaping(WarehouseEnv(stage=1), weight=-1)

class TestGoalDirection(unittest.TestCase):

    def make(self, stage):
        return GoalDirection(ScaleObservation(WarehouseEnv(stage=stage)))

    def test_adds_four_values(self):
        env = self.make(1)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs.shape, (216,))
        self.assertEqual(env.observation_space.shape, (216,))
        self.assertTrue(env.observation_space.contains(obs))

    def test_points_to_package_before_pickup(self):
        obs, _ = self.make(1).reset(seed=0)  # forklift (0,0), package (0,4)
        np.testing.assert_allclose(obs[212:214] * 9, [0, 4], atol=1e-5)

    def test_points_to_delivery_after_pickup(self):
        env = self.make(1)
        env.reset(seed=0)
        for action in (3, 3, 3, 3):  # right x4 -> pick up at (0,4)
            obs, *_ = env.step(action)
        np.testing.assert_allclose(obs[212:214] * 9, [4, 0], atol=1e-5)  # delivery (4,4)

    def test_no_charger_gives_zeros(self):
        obs, _ = self.make(3).reset(seed=0)
        np.testing.assert_allclose(obs[214:216], [0, 0])

    def test_points_to_charger_in_stage5(self):
        obs, _ = self.make(5).reset(seed=0)  # forklift (0,0), charger (4,4)
        np.testing.assert_allclose(obs[214:216] * 9, [4, 4], atol=1e-5)

    def test_original_values_unchanged(self):
        plain = ScaleObservation(WarehouseEnv(stage=4))
        wrapped = self.make(4)
        a, _ = plain.reset(seed=7)
        b, _ = wrapped.reset(seed=7)
        np.testing.assert_array_equal(a, b[:212])

class TestTrainLoop(unittest.TestCase):

    def test_short_curriculum_run_writes_outputs(self):
        from train import train
        with tempfile.TemporaryDirectory() as folder:
            _, summary = train(mode="curriculum", episodes=6, seed=0, warmup=64, window=2,
                               min_episodes=2, max_episodes_per_stage=2, eval_episodes=1,
                               promotion_eval_episodes=1, out_dir=folder, verbose=False)
            for name in ("metrics.csv", "summary.json", "model.pt"):
                self.assertTrue(os.path.exists(os.path.join(folder, name)))
            # Six episodes with a 2-episode budget per stage reaches Stage 4.
            self.assertEqual(summary["final_training_stage"], 4)
            self.assertEqual([h["stage"] for h in summary["stage_history"]], [1, 2, 3])
            self.assertEqual(len(summary["evaluation"]), 5)
            # Fix 1: a checkpoint and a greedy check at each promotion.
            for stage in (1, 2, 3):
                self.assertTrue(os.path.exists(os.path.join(folder, f"model_after_stage{stage}.pt")))
            # After Stage N, every finished stage 1..N is tested.
            for record in summary["stage_history"]:
                tested = [result["stage"] for result in record["evaluation"]]
                self.assertEqual(tested, list(range(1, record["stage"] + 1)))

    def test_direct_mode_stays_on_stage(self):
        from train import train
        _, summary = train(mode="direct", stage=3, episodes=3, seed=0, warmup=64, window=2,
                           min_episodes=2, max_episodes_per_stage=2, eval_episodes=1, verbose=False)
        self.assertEqual(summary["final_training_stage"], 3)
        self.assertEqual(summary["stage_history"], [])
        self.assertEqual([e["stage"] for e in summary["evaluation"]], [3])

    def test_invalid_mode(self):
        from train import train
        with self.assertRaises(ValueError):
            train(mode="random", verbose=False)


class TestReviewAndBestModel(unittest.TestCase):
    """Fix 4: review episodes against forgetting, and keeping the best network."""

    def run_train(self, folder=None, **overrides):
        from train import train
        settings = dict(mode="curriculum", episodes=40, seed=0, warmup=64, window=2,
                        min_episodes=2, max_episodes_per_stage=4, eval_episodes=1,
                        promotion_eval_episodes=1, out_dir=folder, verbose=False)
        settings.update(overrides)
        return train(**settings)

    def read_rows(self, folder):
        import csv
        with open(os.path.join(folder, "metrics.csv"), newline="") as f:
            return list(csv.DictReader(f))

    def test_reviews_only_use_finished_stages(self):
        with tempfile.TemporaryDirectory() as folder:
            _, summary = self.run_train(folder, review_prob=0.5)
            rows = self.read_rows(folder)
        reviews = [row for row in rows if row["review"] == "1"]
        self.assertGreater(len(reviews), 0)
        # A review is always on an earlier stage than the next regular episode's stage.
        next_regular = None
        for row in reversed(rows):
            if row["review"] == "0":
                next_regular = int(row["stage"])
            elif next_regular is not None:
                self.assertLess(int(row["stage"]), next_regular)

    def test_reviews_do_not_count_toward_promotion(self):
        with tempfile.TemporaryDirectory() as folder:
            _, summary = self.run_train(folder, review_prob=0.5)
            rows = self.read_rows(folder)
        for record in summary["stage_history"]:
            counted = [row for row in rows if row["review"] == "0" and int(row["stage"]) == record["stage"]]
            self.assertEqual(len(counted), record["episodes"])

    def test_review_prob_zero_means_no_reviews(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_train(folder, review_prob=0.0)
            rows = self.read_rows(folder)
        self.assertTrue(all(row["review"] == "0" for row in rows))

    def test_direct_mode_never_reviews(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_train(folder, mode="direct", stage=2, episodes=6, review_prob=1.0)
            rows = self.read_rows(folder)
        self.assertTrue(all(row["review"] == "0" and row["stage"] == "2" for row in rows))

    def test_best_model_saved_and_evaluated(self):
        with tempfile.TemporaryDirectory() as folder:
            _, summary = self.run_train(folder, mode="direct", stage=1, episodes=6, review_prob=0.0)
            self.assertTrue(os.path.exists(os.path.join(folder, "model_best.pt")))
        best = summary["best"]
        self.assertEqual(best["stage"], 1)
        self.assertGreaterEqual(best["episode"], 2)  # needs a full window first
        self.assertEqual([r["stage"] for r in best["evaluation"]], [1])

    def test_final_network_is_restored_after_best_evaluation(self):
        agent, summary = self.run_train(mode="direct", stage=1, episodes=6, review_prob=0.0)
        from train import train
        twin, _ = self.run_train(mode="direct", stage=1, episodes=6, review_prob=0.0)
        for a, b in zip(agent.q_network.state_dict().values(), twin.q_network.state_dict().values()):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
