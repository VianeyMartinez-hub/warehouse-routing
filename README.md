# Warehouse Routing

CS 4320 group project using reinforcement learning to route a forklift through a warehouse.

## Current progress

Stage 1 currently defines a 10 x 10 warehouse, the starting state, observation and action spaces, and `reset()`. The forklift starts at `(0, 0)`, the package is at `(0, 4)`, and the delivery location is at `(4, 4)`.

Movement is not implemented yet. Calling `step()` raises `NotImplementedError`. Pickup, delivery, rewards, the episode limit, and later stages still need to be implemented.

## Setup and tests

Use Python 3.9 or newer. From the project folder, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

To reset the environment:

```python
from warehouse_env import WarehouseEnv

env = WarehouseEnv(stage=1)
obs, info = env.reset(seed=0)
```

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

## Files

- `warehouse_env.py`: Environment state, spaces, and reset logic.
- `test_warehouse_env.py`: Focused tests for the current implementation.
- `requirements.txt`: NumPy and Gymnasium versions.

Virtual environments and Python caches are excluded from Git.
