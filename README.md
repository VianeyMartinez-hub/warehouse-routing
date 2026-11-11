# Warehouse Routing

CS 4320 group project using reinforcement learning to route a forklift through a warehouse.

## Current progress

Stage 1 currently defines a 10 x 10 warehouse, the starting state, observation and action spaces, and `reset()`. The forklift starts at `(0, 0)`, the package is at `(0, 4)`, and the delivery location is at `(4, 4)`.

The forklift moves one cell per action and stays inside the grid. A regular valid move gives -1, and an attempt to leave the grid gives -2. Every accepted action counts toward the 200-step limit, including blocked moves. At the limit, `truncated` is `True` unless delivery succeeds on that step.

The forklift automatically picks up the package when it reaches `(0, 4)`. Carrying changes to 1 in the observation, and the package coordinates stay the same. Pickup uses the normal -1 movement reward and does not end the episode. The forklift keeps carrying the package when it moves away or revisits the pickup cell. Calling `reset()` clears the carrying status.

Reaching `(4, 4)` while carrying the package automatically delivers it. That step gives +20 total, sets `terminated=True` and `info["delivered"]=True`, and clears the carrying status. Delivery takes priority over the step limit, so `truncated=False` even for delivery on step 200. Reaching the delivery cell without the package does not complete the task.

After delivery or a timeout, call `reset()` before taking another action. Reset restores the starting positions, clears carrying and delivery status, and sets the step counter to zero.

The route right four times, then down four times, completes delivery in eight moves with a total reward of +13. Stages 2-5 are not implemented yet.

## Setup and tests

Use Python 3.9 or newer. From the project folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

To create the environment and take one step:

```python
from warehouse_env import WarehouseEnv

env = WarehouseEnv(stage=1)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(3)  # Move right.

if terminated or truncated:
    obs, info = env.reset()
```

To run Gymnasium's API checker without rendering checks:

```bash
python -c "from gymnasium.utils.env_checker import check_env; from warehouse_env import WarehouseEnv; check_env(WarehouseEnv(), skip_render_check=True)"
```

Stage 1 has no renderer and is created directly rather than through `gymnasium.make()`.

## Shared interface

The observation is a NumPy array with 212 values and dtype `float32`. Coordinates use `(row, column)`, with values from 0 to 9.

| Index or slice | Meaning |
| --- | --- |
| `0:2` | Forklift position |
| `2:4` | Package position |
| `4:6` | Delivery position |
| `6` | Carrying package: 0 or 1 |
| `7:107` | Wall map: 0 = empty, 1 = wall |
| `107:207` | Moving obstacle map |
| `207` | Battery level, from 0 to 100 |
| `208` | Battery constraints enabled: 0 or 1 |
| `209:211` | Charging station position |
| `211` | Charging station enabled: 0 or 1 |

Map cells use row order: `row * 10 + column`. Moving obstacle codes are 0 = empty, 1 = up, 2 = down, 3 = left, 4 = right, and 5 = stopped. The number of moving obstacles is still undecided.

In Stage 1, both maps are empty, the battery reads 100, and battery constraints and the charger are disabled. Charger coordinates are placeholders while the charger is disabled.

The action space is `Discrete(4)`: 0 = up, 1 = down, 2 = left, and 3 = right. `reset()` returns `(obs, info)`, where `info["delivered"]` starts as `False`.

`step(action)` returns `(obs, reward, terminated, truncated, info)`. Actions outside the action space raise `ValueError` without changing the state or step counter.

For training, keep both `terminated` and `truncated` in stored transitions. Either flag ends the episode, but only `terminated` removes the future-value term from the learning target. `info["delivered"]` records success. DQN can use the fixed-length observation; tabular Q-learning can use `tuple(obs)` as its state key.

Stage 1 uses fixed positions and deterministic movement, so the same actions give the same results across seeds. For repeatable random action sampling, also call `env.action_space.seed(seed)`.

## Files

- `warehouse_env.py`: Stage 1 environment with movement, pickup, delivery, and episode limits.
- `test_warehouse_env.py`: Focused tests for the current implementation.
- `requirements.txt`: NumPy and Gymnasium versions.

Virtual environments and Python caches are excluded from Git.
