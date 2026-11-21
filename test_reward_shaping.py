
import unittest

from reward_shaping import manhattan_distance, get_current_goal, calculate_shaping_reward


class TestRewardShaping(unittest.TestCase):

    def test_manhattan_distance(self):
        self.assertEqual(manhattan_distance((0, 0), (0, 4)), 4)
        self.assertEqual(manhattan_distance((1, 2), (4, 6)), 7)
        self.assertEqual(manhattan_distance((3, 3), (3, 3)), 0)
        self.assertEqual(manhattan_distance((5, 1), (2, 4)), 6)

    def test_goal_is_package_when_not_carrying(self):
        observation = [0, 0, 0, 4, 4, 4, 0]

        goal = get_current_goal(observation)

        self.assertEqual(goal[0], 0)
        self.assertEqual(goal[1], 4)

    def test_goal_is_delivery_when_carrying(self):
        observation = [1, 2, 0, 4, 4, 4, 1]

        goal = get_current_goal(observation)

        self.assertEqual(goal[0], 4)
        self.assertEqual(goal[1], 4)

    
    def test_moving_closer_gives_positive_shaping(self):
        state = [0, 0, 0, 4, 4, 4, False]
        next_state = [0, 1, 0, 4, 4, 4, False]

        reward = calculate_shaping_reward(state, next_state, 0.99)

        self.assertAlmostEqual(reward, 1.03)

    def test_moving_farther_gives_negative_shaping(self):
        state = [0, 0, 0, 4, 4, 4, False]
        next_state = [0, 0, 0, 4, 4, 4, False]

        # Simulate a move farther from the package.
        next_state[0] = 1
        next_state[1] = 0

        reward = calculate_shaping_reward(state, next_state, 0.99)

        self.assertAlmostEqual(reward, -0.95)

    def test_terminal_state_uses_zero_potential(self):
        state = [3, 3, 0, 4, 4, 4, True]
        next_state = [4, 4, 0, 4, 4, 4, True]

        reward = calculate_shaping_reward(
            state, next_state, 0.99, terminated=True
        )

        self.assertAlmostEqual(reward, 2.0)

if __name__ == "__main__":
    unittest.main()
