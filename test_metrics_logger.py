
import unittest

from metrics_logger import MetricsLogger


class TestMetricsLogger(unittest.TestCase):

    def setUp(self):
        self.logger = MetricsLogger(
            window_size=5,
            success_threshold=0.8,
            required_consecutive_windows=2
        )

    def test_log_episode(self):
        self.logger.log_episode(1, 15.5, 42, True)

        self.assertEqual(len(self.logger.episodes), 1)
        self.assertEqual(self.logger.episodes[0]["episode"], 1)
        self.assertEqual(self.logger.episodes[0]["total_reward"], 15.5)
        self.assertEqual(self.logger.episodes[0]["steps"], 42)
        self.assertTrue(self.logger.episodes[0]["success"])

    def test_success_rate(self):
        self.logger.log_episode(1, 10, 40, True)
        self.logger.log_episode(2, -5, 50, False)
        self.logger.log_episode(3, 15, 35, True)

        self.assertAlmostEqual(self.logger.get_success_rate(), 2 / 3)

    def test_average_steps_per_delivery(self):
        self.logger.log_episode(1, 10, 40, True)
        self.logger.log_episode(2, -5, 50, False)
        self.logger.log_episode(3, 15, 60, True)

        self.assertAlmostEqual(
            self.logger.get_average_steps_per_delivery(), 50.0
        )

    def test_no_successful_deliveries(self):
        self.logger.log_episode(1, -5, 50, False)

        self.assertIsNone(
            self.logger.get_average_steps_per_delivery()
        )

    def test_rolling_window(self):
        for i in range(1, 7):
            self.logger.log_episode(i, 10, 40, i != 1)

        self.assertEqual(len(self.logger.recent_episodes), 5)
        self.assertAlmostEqual(self.logger.get_success_rate(), 1.0)

    def test_empty_logger(self):
        self.assertEqual(self.logger.get_success_rate(), 0.0)
        self.assertIsNone(
            self.logger.get_average_steps_per_delivery()
        )
        self.assertFalse(self.logger.check_convergence())

    def test_convergence(self):
        # First full evaluation window: 5/5 successes.
        for i in range(1, 6):
            self.logger.log_episode(i, 20, 30, True)

        self.assertFalse(self.logger.check_convergence())

        # Second full evaluation window: 5/5 successes.
        for i in range(6, 11):
            self.logger.log_episode(i, 20, 30, True)

        self.assertTrue(self.logger.check_convergence())

    def test_invalid_episode_data(self):
        invalid_records = [
            (0, 10, 40, True),
            (1, 10, 0, True),
            (1, 10, 40, "yes")
        ]

        for record in invalid_records:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    self.logger.log_episode(*record)


if __name__ == "__main__":
    unittest.main()
