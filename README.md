# Warehouse Routing

CS 4320 group project using reinforcement learning to route a forklift through a warehouse.

## Current progress

Stage 1 currently defines a 10 x 10 warehouse, the starting state, observation and action spaces, and `reset()`. The forklift starts at `(0, 0)`, the package is at `(0, 4)`, and the delivery location is at `(4, 4)`.

The forklift moves one cell per action and stays inside the grid. A regular valid move gives -1, and an attempt to leave the grid gives -2. Every accepted action counts toward the 200-step limit, including blocked moves. At the limit, `truncated` is `True` unless delivery succeeds on that step.

The forklift automatically picks up the package when it reaches `(0, 4)`. Carrying changes to 1 in the observation, and the package coordinates stay the same. Pickup uses the normal -1 movement reward and does not end the episode. The forklift keeps carrying the package when it moves away or revisits the pickup cell. Calling `reset()` clears the carrying status.

Reaching `(4, 4)` while carrying the package automatically delivers it. That step gives +20 total, sets `terminated=True` and `info["delivered"]=True`, and clears the carrying status. Delivery takes priority over the step limit, so `truncated=False` even for delivery on step 200. Reaching the delivery cell without the package does not complete the task.

After delivery or a timeout, call `reset()` before taking another action. Reset restores the starting positions, clears carrying and delivery status, and sets the step counter to zero.

In Stage 1, the route right four times, then down four times, completes delivery in eight moves with a total reward of +13.

Stage 2 adds three fixed walls at `(2, 3)`, `(2, 4)`, and `(2, 5)`. Use `WarehouseEnv(stage=2)` to select it. Trying to enter a wall leaves the forklift in place, gives -2, and counts as a step. The route right four times, down once, right twice, down three times, then left twice delivers in 12 moves for a total reward of +9. The starting positions, actions, pickup, delivery, and episode limit stay the same as Stage 1. Reset restores the stage's wall layout.

Stage 3 keeps the same walls and forklift start, but samples new package and delivery locations on each reset. Use `WarehouseEnv(stage=3)`. Both locations are chosen without replacement from non-wall cells other than `(0, 0)`. Eligible cells use row order, and sampling uses Gymnasium's seeded random generator. Every open cell in this fixed wall layout is reachable.

Calling `reset(seed=42)` reproduces a layout. Further calls to `reset()` advance the generator and can produce different layouts. The observation shape, actions, rewards, and episode rules stay the same.

Stage 4 adds two horizontal moving obstacles. Use `WarehouseEnv(stage=4)`. One starts at `(5, 2)` facing right, and the other starts at `(7, 7)` facing left. Their starting cells are excluded when sampling package and delivery locations. Obstacles can pass over goal cells later without moving or collecting the package.

The forklift acts first. Trying to enter a currently occupied obstacle cell gives -2 and leaves the forklift in place. After pickup and delivery checks, each obstacle moves one cell. At a wall, boundary, or the forklift, it reverses and tries the opposite direction. If that cell is also blocked, it stays in place. Neither attempt can move an obstacle into the forklift. Obstacle movement has no extra reward penalty. Blocked forklift moves still advance the patrols and step counter. Successful delivery gives +20 and ends the episode before obstacles move again.

The moving-obstacle map describes positions and facing directions after each step: 3 means left and 4 means right. There is no hidden patrol timer. Reset restores both patrols, and seeded reset/action sequences are reproducible.

Stage 4 tests found and replayed delivery routes in 16, 15, 14, 17, and 17 steps for seeds 0, 7, 19, 42, and 4320. The search uses the actual movement rules and exists only in the tests. This checks those layouts, not every possible randomized layout or a learned policy. Short DQN/replay integration checks passed for seeds 0, 7, and 42.

Stage 5 adds battery constraints and a fixed charging station at `(4, 4)`. Use `WarehouseEnv(stage=5)`. It keeps Stage 4's walls, moving obstacles, and randomized goals, but excludes the charger when sampling goals.

Battery starts at 100, and every accepted action costs 4 units, including blocked moves. Ending a step on the charger restores 100 without an extra action or reward bonus. This also works while carrying a package or already on the station. Invalid action values still raise an error without consuming battery or a step.

After forklift movement, battery is consumed, then pickup and delivery are checked. Delivery succeeds for +20 even on the last battery units. Otherwise, charging happens before the depletion check. If battery is still zero, the episode ends with `terminated=True`, `truncated=False`, and `info["battery_depleted"]=True`. That step receives an additional -200 penalty, giving -201 for a valid move or -202 for a blocked move. The penalty applies only to battery failure, once per episode. Obstacles do not move again after delivery or battery failure. Call `reset()` before another action. On nonterminal steps, obstacles move before checking the 200-step limit.

Stage 5 includes `info["battery_depleted"]` on reset and every step; it is false unless battery failure ends the episode. Stages 1-4 keep their existing info format and disabled battery behavior.

Test-only battery-aware search found and replayed deliveries in 15, 16, 12, 28, 17, and 15 steps for seeds 0, 7, 19, 21, 42, and 4320. Seed 21 required charging and completed with one charger visit. All six sampled layouts finished within 200 steps; this does not establish feasibility for every layout or trained-agent performance. Short DQN/replay checks passed for delivery, battery failure, and timeout transitions using seeds 0, 7, and 21.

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

The environments have no renderer and are created directly rather than through `gymnasium.make()`.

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

Map cells use row order: `row * 10 + column`. Moving obstacle codes are 0 = empty, 1 = up, 2 = down, 3 = left, 4 = right, and 5 = stopped. Stage 4 uses two obstacles and only the left/right codes. An obstacle blocked in both directions keeps its reversed facing direction in the map even while staying in place.

In Stage 1, both maps are empty, the battery reads 100, and battery constraints and the charger are disabled. Charger coordinates are placeholders while the charger is disabled.

In Stage 2, the wall map has three 1s at the fixed wall positions. The observation stays at 212 values. Moving obstacles and battery constraints remain disabled.

Stage 3 uses the same wall map and updates observation values `2:4` and `4:6` with the sampled package and delivery coordinates. Moving obstacles and battery constraints remain disabled. DQN's input size and the replay transition format do not change.

Stage 4 fills the existing moving-obstacle map at `107:207`. The observation remains 212 `float32` values, with the same four actions and replay transition format. Battery constraints remain disabled.

Stage 5 uses `207` for current battery, `208` for the enabled battery flag, `209:211` for charger coordinates `(4, 4)`, and `211` for the enabled charger flag. Reset sets these values to `[100, 1, 4, 4, 1]`. The observation shape, four actions, and replay transition format stay unchanged. Both delivery and battery failure are terminal; a time-limit cutoff is truncated.

The action space is `Discrete(4)`: 0 = up, 1 = down, 2 = left, and 3 = right. `reset()` returns `(obs, info)`, where `info["delivered"]` starts as `False`.

`step(action)` returns `(obs, reward, terminated, truncated, info)`. Actions outside the action space raise `ValueError` without changing the state or step counter.

For training, keep both `terminated` and `truncated` in stored transitions. Either flag ends the episode, but only `terminated` removes the future-value term from the learning target. `info["delivered"]` records success. DQN can use the fixed-length observation; tabular Q-learning can use `tuple(obs)` as its state key.

Stages 1 and 2 use fixed positions and deterministic movement, so the same actions give the same results across seeds. For repeatable random action sampling, also call `env.action_space.seed(seed)`.

## Tabular Q-learning

`q_learning.py` uses `(row, column, carrying)` from the raw observation to index a zero-filled `(10, 10, 2, 4)` NumPy table. Use a separate table for each stage. This compact state works for the fixed layouts in Stages 1 and 2.

The current Q-learning baseline is only for Stages 1 and 2. It has not been updated for Stages 3-5; randomized goals require package and delivery coordinates, moving obstacles require their positions and directions, and Stage 5 also requires battery information in the table's state.

Training uses epsilon-greedy actions with random tie-breaking. It records delivery success, reward, steps, and both ending flags for each episode. Evaluation uses epsilon 0 and leaves the table unchanged. A terminal delivery removes future value from the update; a timeout still bootstraps.

Run the initial Stage 1 experiment from Python:

```python
from q_learning import train, evaluate
from warehouse_env import WarehouseEnv

env = WarehouseEnv(stage=1)
q_table, training = train(env, episodes=500, seed=0,
                          alpha=0.1, gamma=0.99, epsilon=0.2)
evaluation = evaluate(env, q_table, episodes=20, seed=0)
print(evaluation["success_rate"])
print(evaluation["average_reward"])
print(evaluation["average_steps"])
```

The initial Stage 1 seed-0 run delivered in 482 of 500 training episodes. Success increased from 34/50 in the first 50 episodes to 50/50 in the last 50. Greedy evaluation delivered in all 20 episodes, with an average reward of +13 and 8 steps.

Stage 2 used a fresh zero-filled table with the same settings: 500 episodes, seed 0, alpha 0.1, gamma 0.99, and epsilon 0.2. It delivered in 439/500 training episodes (87.8%).

| Stage 2 training window | Deliveries | Average reward | Average steps |
| --- | --- | --- | --- |
| First 50 episodes | 25/50 | -149.06 | 148.34 |
| Last 50 episodes | 50/50 | +4.52 | 15.88 |

All 20 Stage 2 greedy evaluation episodes delivered in 12 steps for +9 reward. Evaluation used seed 0 and did not change the table. The first greedy route was right four times, left once, down once, left once, down three times, then right twice. It goes around the left end of the walls and matches the known shortest length.

Both stage results are from one training seed, not a multi-seed comparison. To repeat Stage 2, use `WarehouseEnv(stage=2)` in the example above; `train()` creates a new table each time.

## DQN agent (Phase 1)

`dqn_agent.py` contains the Q-network, epsilon-greedy action selection, and a target network. The network maps the 212-value observation to one Q-value per action (128 → 128 hidden units). Epsilon decays linearly, for example from 1.0 to 0.05. The target network is a frozen copy of the Q-network that computes learning targets and is synced every `target_update_every` learning steps.

By default the agent uses Double DQN targets: the Q-network chooses the best next action and the target network scores it. Using one network for both tends to overestimate Q-values, because it favors actions whose scores happen to be too high. Pass `double_dqn=False` to `DQNAgent` for plain DQN targets, where the target network both chooses and scores the next action.

Training uses Huber loss with gradient clipping.

`agent.learn(batch)` takes the six arrays returned by `ReplayBuffer.sample()`. Only `terminated` removes the future-value term from the target; `truncated` transitions are still bootstrapped, because a timeout does not mean the next state has no future.

Wrap the environment with `ScaleObservation` from `wrappers.py` before training. It divides each value by its maximum from the observation space so all inputs are between 0 and 1 (for example, battery 100 becomes 1.0).

```python
from dqn_agent import DQNAgent, EpsilonSchedule
from warehouse_env import WarehouseEnv
from wrappers import ScaleObservation

env = ScaleObservation(WarehouseEnv(stage=1))
agent = DQNAgent(state_dim=212, n_actions=4, epsilon=EpsilonSchedule(1.0, 0.05, 8_000), seed=0)
obs, info = env.reset(seed=0)
action = agent.select_action(obs, step=0)        # explores (epsilon from the schedule)
action = agent.select_action(obs, greedy=True)   # evaluation
loss = agent.learn(buffer.sample(64))
```

Run everyone's tests (environment, replay buffer, and DQN agent) together:

```bash
python -m unittest
```

Sanity checks that training actually works:

```bash
python sanity_check.py stage1     # greedy policy should reach +13 in 8 steps
python sanity_check.py cartpole   # greedy policy should average at least 100 (random is ~22)
```

## Curriculum training (Phase 2)

`train.py` is the full training loop. It connects the environment, DQN agent, replay buffer, reward shaping, and metrics logger, and adds the curriculum (Required Technique 1).

The curriculum starts on Stage 1 and moves up one stage at a time. After at least 100 episodes on a stage, the agent moves up when it delivered in at least 90% of the last 100 episodes. If a stage reaches 1,500 episodes without that, the agent moves up anyway, and the stage history records `"budget"` instead of `"mastered"`. Stage 5 is the last stage and never promotes.

On each promotion, one network and one replay buffer carry over, since all stages share the 212-value observation and four actions. Older-stage experiences stay in the buffer to reduce forgetting. Epsilon restarts at 0.3 and decays to 0.05 over 10,000 steps so the agent explores the new stage's features.

Reward shaping uses `PotentialShaping` from `wrappers.py`, which wraps Aadvika's `calculate_shaping_reward`. The wrapper order matters: shaping needs raw grid coordinates, so it goes inside `ScaleObservation`:

```python
from train import make_env
env = make_env(stage=3, shaping=True)  # ScaleObservation(PotentialShaping(WarehouseEnv(stage=3)))
```

The wrapper stores the unshaped reward in `info["env_reward"]` and the bonus in `info["shaping_bonus"]`. Logged returns and evaluations always use the unshaped reward, so shaped and unshaped runs compare fairly.

Run it from the project folder:

```bash
python train.py --mode curriculum                 # Stages 1 -> 5
python train.py --mode direct --stage 5           # baseline: straight to Stage 5
python train.py --mode curriculum --no-shaping    # curriculum without shaping
python train.py --mode curriculum --seed 1        # another seed
python train.py --mode curriculum --no-double-dqn # plain DQN instead of Double DQN
```

Each run writes to `runs/<name>/`, for example `runs/curriculum_shaped_seed0/`:

- `metrics.csv`: one row per training episode with stage, unshaped and shaped return, steps, delivery, battery failure, timeout, epsilon, mean loss, and rolling stage success rate.
- `summary.json`: settings (including whether shaping and Double DQN were on), stage history, and final greedy evaluation.
- `model.pt`: trained Q-network weights.

Run names add `_nodouble` when Double DQN is off, for example `runs/curriculum_shaped_nodouble_seed0/`, so plain DQN runs never overwrite Double DQN runs.

The final evaluation is greedy (epsilon 0) and unshaped, and uses 100 episodes per stage on seeds 10,000-10,099. Those seeds are separate from training, so Stage 3-5 layouts are new to the agent. Curriculum runs are evaluated on all five stages, and direct runs only on their own stage.

`test_curriculum.py` covers promotion rules, the shaping wrapper, and short training runs.

## Files

- `warehouse_env.py`: Stages 1-5, including static walls, randomized goals, moving obstacles, battery constraints, and automatic charging.
- `test_warehouse_env.py`: Focused tests for the current implementation.
- `q_learning.py`: Tabular Q-learning functions, training, and greedy evaluation.
- `test_q_learning.py`: Tests for Q-learning updates and episode loops.
- `replay_buffer.py`: Experience replay buffer with `push()` and `sample()`.
- `test_replay_buffer.py`: Tests for the replay buffer.
- `dqn_agent.py`: DQN agent with Q-network, epsilon-greedy action selection, and target network.
- `wrappers.py`: `ScaleObservation`, which scales observations to the range 0 to 1.
- `test_dqn_agent.py`: Tests for the DQN agent and observation scaling.
- `sanity_check.py`: Short training runs on Stage 1 and CartPole.
- `reward_shaping.py`: Potential-based reward shaping using Manhattan distance to the current goal.
- `metrics_logger.py`: Rolling success rate, steps per delivery, and convergence checks.
- `curriculum.py`: Stage order and promotion rules for curriculum training.
- `train.py`: Full DQN training loop with curriculum and direct modes, logging, and greedy evaluation.
- `test_reward_shaping.py`, `test_metrics_logger.py`, `test_curriculum.py`: Tests for the modules above.
- `requirements.txt`: NumPy, Gymnasium, and PyTorch versions.

Virtual environments, Python caches, saved models (`*.pt`), and training output (`runs/`) are excluded from Git.
