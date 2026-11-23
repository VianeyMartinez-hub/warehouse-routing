import gymnasium as gym
from gymnasium import spaces
import numpy as np


class WarehouseEnv(gym.Env):
    def __init__(self, stage=1):
        super().__init__()
        if stage not in (1, 2, 3, 4, 5):
            raise NotImplementedError("Only Stages 1-5 are implemented.")

        self.stage = stage
        self.grid_size = 10
        self.max_steps = 200

        # Actions: 0 = up, 1 = down, 2 = left, 3 = right.
        self.action_space = spaces.Discrete(4)

        high = np.ones(212, dtype=np.float32)
        high[0:6] = 9
        high[107:207] = 5
        high[207] = 100
        high[209:211] = 9
        self.observation_space = spaces.Box(
            low=np.zeros(212, dtype=np.float32), high=high, dtype=np.float32
        )

        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.forklift_position = (0, 0)
        self.package_position = (0, 4)
        self.delivery_position = (4, 4)
        self.carrying = False
        self.delivered = False
        self.step_count = 0
        self.battery = 100
        self.battery_depleted = False
        self.charging_station = (4, 4) if self.stage == 5 else None
        self.walls = {(2, 3), (2, 4), (2, 5)} if self.stage >= 2 else set()
        self.moving_obstacles = []
        if self.stage >= 4:
            self.moving_obstacles = [
                {"position": (5, 2), "direction": 1},
                {"position": (7, 7), "direction": -1},
            ]
        if self.stage >= 3:
            occupied = {obstacle["position"] for obstacle in self.moving_obstacles}
            cells = [(row, column) for row in range(self.grid_size)
                     for column in range(self.grid_size)
                     if (row, column) not in self.walls
                     and (row, column) != self.forklift_position
                     and (row, column) != self.charging_station
                     and (row, column) not in occupied]
            package_index, delivery_index = self.np_random.choice(
                len(cells), size=2, replace=False
            )
            self.package_position = cells[package_index]
            self.delivery_position = cells[delivery_index]
        info = {"delivered": self.delivered}
        if self.stage == 5:
            info["battery_depleted"] = self.battery_depleted
        return self._get_obs(), info

    def _get_obs(self):
        obs = np.zeros(212, dtype=np.float32)
        obs[0:2] = self.forklift_position
        obs[2:4] = self.package_position
        obs[4:6] = self.delivery_position
        obs[6] = self.carrying

        for row, column in self.walls:
            obs[7 + row * self.grid_size + column] = 1

        # Moving obstacles: 0 = empty, 1 = up, 2 = down, 3 = left, 4 = right, 5 = stopped.
        # Both maps use row order: cell index = row * 10 + column.
        for obstacle in self.moving_obstacles:
            row, column = obstacle["position"]
            obs[107 + row * self.grid_size + column] = 4 if obstacle["direction"] == 1 else 3
        obs[207] = self.battery
        if self.stage == 5:
            obs[208] = 1
            obs[209:211] = self.charging_station
            obs[211] = 1
        return obs

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError("Action must be 0 (up), 1 (down), 2 (left), or 3 (right).")
        if self.delivered or self.battery_depleted or self.step_count >= self.max_steps:
            raise RuntimeError("Episode has ended; call reset() before step().")

        moves = ((-1, 0), (1, 0), (0, -1), (0, 1))
        row_change, column_change = moves[int(action)]
        row, column = self.forklift_position
        next_row = row + row_change
        next_column = column + column_change
        occupied = {obstacle["position"] for obstacle in self.moving_obstacles}

        can_move = (0 <= next_row < self.grid_size and 0 <= next_column < self.grid_size
                    and (next_row, next_column) not in self.walls
                    and (next_row, next_column) not in occupied)
        if can_move:
            self.forklift_position = (next_row, next_column)
            reward = -1
        else:
            reward = -2

        if self.stage == 5:
            self.battery = max(0, self.battery - 4)

        if can_move:
            if not self.carrying and self.forklift_position == self.package_position:
                self.carrying = True
            if self.carrying and self.forklift_position == self.delivery_position:
                self.carrying = False
                self.delivered = True
                reward = 20
        if self.stage == 5:
            if not self.delivered and self.forklift_position == self.charging_station:
                self.battery = 100
            self.battery_depleted = self.battery == 0 and not self.delivered
            if self.battery_depleted:
                reward -= 200

        if not self.delivered and not self.battery_depleted:
            for obstacle in self.moving_obstacles:
                row, column = obstacle["position"]
                next_cell = (row, column + obstacle["direction"])
                if (not 0 <= next_cell[1] < self.grid_size
                        or next_cell in self.walls or next_cell == self.forklift_position):
                    obstacle["direction"] *= -1
                    next_cell = (row, column + obstacle["direction"])
                # Check the reversed move too, so obstacles cannot hit the forklift.
                if (0 <= next_cell[1] < self.grid_size
                        and next_cell not in self.walls and next_cell != self.forklift_position):
                    obstacle["position"] = next_cell

        self.step_count += 1
        terminated = self.delivered or self.battery_depleted
        truncated = self.step_count >= self.max_steps and not terminated
        info = {"delivered": self.delivered}
        if self.stage == 5:
            info["battery_depleted"] = self.battery_depleted
        return self._get_obs(), reward, terminated, truncated, info
