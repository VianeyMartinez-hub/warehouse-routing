
import unittest

from reward_shaping import manhattan_distance, get_current_goal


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


if __name__ == "__main__":
    unittest.main()
