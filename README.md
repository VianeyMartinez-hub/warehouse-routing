# Learning to Deliver: Deep Reinforcement Learning for Warehouse Routing

## Project Overview

This CS 4320 AI Decision Making project studies how a forklift can learn to collect and deliver a package in a warehouse. We compare a tabular Q-learning baseline with direct and curriculum DQN training, including experience replay and optional reward shaping.

**Team:** Vianey Martinez, Daniela Castro Enriquez, and Aadvika Pandey.

The repository contains the completed environment, learning methods, automated tests, and summaries and training CSVs for 15 final runs: five conditions with three training seeds each.

## Warehouse Environment

[warehouse_env.py](warehouse_env.py) implements a Gymnasium environment on a **10 × 10 grid**. The forklift starts at `(0, 0)`. Pickup and delivery happen automatically when it enters the relevant cell; delivery requires carrying the package.

| Stage | Features |
|---|---|
| 1 | Open grid; package at `(0, 4)` and delivery at `(4, 4)` |
| 2 | Adds fixed walls at `(2, 3)`, `(2, 4)`, and `(2, 5)` |
| 3 | Keeps walls and randomizes package and delivery locations at reset |
| 4 | Adds horizontal moving obstacles starting at `(5, 2)` facing right and `(7, 7)` facing left |
| 5 | Adds battery limits and a fixed charger at `(4, 4)` |

Random goals are sampled without replacement from valid cells, excluding walls, the forklift start, initial obstacle cells, and the charger when enabled. Obstacles may later occupy goal cells. The forklift acts first; obstacles then move unless delivery or battery failure has ended the episode. They reverse at boundaries, walls, or the forklift, and remain in place if both directions are blocked. They never enter the forklift's cell.

Stage 5 starts with **100 battery units** and consumes **4 per action**, including blocked moves. Ending a step on the charger restores 100 without an extra action, including while carrying. Delivery and charging take priority over depletion.

| Outcome | Environment reward |
|---|---:|
| Valid movement, including pickup | −1 |
| Blocked by a boundary, wall, or moving obstacle | −2 |
| Successful delivery | +20 total for the step |
| Battery-depletion termination | Additional −200: final step is −201 or −202 |

Delivery and battery failure return `terminated=True`. Otherwise, reaching **200 actions** returns `truncated=True`. Terminal outcomes take precedence over the time limit. Reset before acting again after an episode ends. `info["delivered"]` tracks success; Stage 5 also reports `info["battery_depleted"]`.

### Shared interface

The raw observation is a **212-value NumPy `float32` array**. Coordinates use `(row, column)`.

| Slice/index | Contents |
|---|---|
| `0:2`, `2:4`, `4:6` | Forklift, package, and delivery coordinates |
| `6` | Carrying flag |
| `7:107` | 100-cell wall map |
| `107:207` | 100-cell obstacle position/direction map |
| `207`, `208` | Battery level and enabled flag |
| `209:211`, `211` | Charger coordinates and enabled flag |

Maps use row-major order. Current moving obstacles use direction codes 3 (left) and 4 (right), with 0 for empty cells. Battery constraints are disabled in Stages 1–4.

Actions use `Discrete(4)`: **0 = up, 1 = down, 2 = left, 3 = right**. Invalid actions raise `ValueError` without consuming a step.

## Implemented Reinforcement Learning Methods

- **Tabular Q-learning:** [q_learning.py](q_learning.py) retains dense `(10, 10, 2, 4)` tables for fixed-goal Stages 1–2. Stage 5 uses a sparse dictionary keyed by forklift/package/delivery coordinates, carrying status, exact battery, and sorted obstacle positions and directions. Four action values start at zero. Unseen evaluation states return zeros without adding entries. Ties are broken randomly.
- **DQN and Double DQN:** [dqn_agent.py](dqn_agent.py) provides two 128-unit hidden layers, a target network, Adam optimization, Huber loss, and gradient clipping. Double DQN is the default; plain DQN is available with `--no-double-dqn`. Final DQN experiments used Double DQN.
- **Experience replay:** [replay_buffer.py](replay_buffer.py) stores transitions and samples random minibatches. Both ending flags are stored. Delivery and depletion remove the bootstrap term; timeouts retain it in both learning methods.
- **Curriculum:** [curriculum.py](curriculum.py) and [train.py](train.py) advance through Stages 1–5. Defaults require at least 100 episodes and 90% success over the last 100, or advance after 1,500 episodes. The network and replay buffer carry over. Epsilon resets to 0.3 at promotions and decays to 0.05 over 10,000 steps; 20% of subsequent episodes review an earlier stage by default. These are part of the recorded curriculum configuration.
- **Potential-based shaping:** [reward_shaping.py](reward_shaping.py) and [wrappers.py](wrappers.py) add `γΦ(next) − Φ(current)`, using negative Manhattan distance to the current goal and zero potential at terminal states. Shaping is optional during DQN training and disabled during evaluation.

DQN observations are scaled and, by default, extended with four relative goal/charger features, giving **216 inputs**. The underlying environment remains at 212 values. Q-learning uses raw exact states and no shaping. These representation and training differences matter when interpreting comparisons.

## Installation and Setup

The project was tested with **Python 3.9.6**. Use Python 3.9 to reproduce that environment. [requirements.txt](requirements.txt) specifies NumPy 2.0.2, Gymnasium 1.1.1, and PyTorch ≥2.4; PyTorch is not pinned to an exact version, so availability depends on platform and Python version. The saved Q-learning records include the installed versions used for those runs.

```bash
git clone https://github.com/VianeyMartinez-hub/warehouse-routing.git
cd warehouse-routing
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead. Clone access is required if the repository is private.

## Running the Project

Create and step through Stage 5 from Python:

```python
from warehouse_env import WarehouseEnv

env = WarehouseEnv(stage=5)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(3)
if terminated or truncated:
    obs, info = env.reset()
env.close()
```

`reset()` returns `(obs, info)`; `step()` returns `(obs, reward, terminated, truncated, info)`. The environment has no built-in renderer and is instantiated directly.

Inspect command options without training:

```bash
python run_q_learning_experiment.py --help
python train.py --help
```

Run the automated tests:

```bash
python -m unittest discover -v
```

Check the Gymnasium API for all stages, skipping rendering:

```bash
python -c "from gymnasium.utils.env_checker import check_env; from warehouse_env import WarehouseEnv; [check_env(WarehouseEnv(stage=s), skip_render_check=True) for s in range(1, 6)]"
```

Training commands are listed below. They start new experiments, not just inspections of saved results.

## Experiments and Results

All five conditions used training seeds **0, 7, 42** and exactly **250,000 training interactions per seed**. Final Stage 5 evaluation used **100 greedy episodes per model**, with layout seeds **10000–10099**, no learning, and original unshaped rewards including the depletion penalty. These evaluation layouts were also used in earlier pilots; they are not an untouched test set.

The table uses each summary's **top-level final-model evaluation**, not its separate `best` checkpoint evaluation. Means and sample standard deviations are across the three training seeds.

| Condition | Delivery success: seeds 0 / 7 / 42 | Mean ± sample SD |
|---|---|---:|
| Tabular Q-learning, unshaped | 3% / 1% / 1% | 1.67% ± 1.15 percentage points |
| Direct DQN, unshaped | 0% / 0% / 2% | 0.67% ± 1.15 percentage points |
| Curriculum DQN, unshaped | 1% / 0% / 0% | 0.33% ± 0.58 percentage points |
| Direct DQN, shaped | 2% / 2% / 3% | 2.33% ± 0.58 percentage points |
| Curriculum DQN, shaped | 43% / 62% / 35% | **46.67% ± 13.87 percentage points** |

Shaped curriculum DQN had the highest observed success in these runs, with substantial variation across seeds. This does not establish that curriculum alone caused the improvement. Q-learning's mean unseen-state decision rate was 91.71%, and its final tables contained about 239,000 states each, illustrating limited reuse across randomized layouts.

### Saved artifacts

Committed summaries and per-episode CSVs are organized in [results/](results/):

- [results/q_learning/](results/q_learning/): `q_learning5_unshaped_seed{0,7,42}.json` and `.csv`.
- [results/unshaped/](results/unshaped/): `direct5_plain_seed{0,7,42}` and `curriculum_plain_seed{0,7,42}`, each with JSON and CSV files.
- [results/shaped/](results/shaped/): `direct5_shaped_seed{0,7,42}` and `curriculum_shaped_seed{0,7,42}`, each with JSON and CSV files.

Q-learning CSVs include cumulative steps. DQN CSVs contain per-episode `steps`, which can be cumulatively summed across all stages and reviews. All retain partial episodes; exclude `partial=1` when calculating completed-episode outcome rates.

Original run directories and trained models/Q-tables are **local only**, not included in a fresh clone. The Q-learning runner saves settings, per-seed episode records, JSON Q-tables, fingerprints, and aggregate results in new timestamped `runs/stage5_q_learning_steps_*` directories. DQN writes `metrics.csv`, `summary.json`, `model.pt`, and optional best/promotion checkpoints under its named `runs/` folder. `runs/` and `*.pt` are ignored by Git. Obtain original artifacts from the run owner if needed.

Q-learning records training and evaluation runtimes separately, excluding table saving and reload verification. DQN's saved `train_seconds` includes evaluation work, so the recorded times are not directly comparable. DQN evaluation summaries also do not explicitly report charger visits or timeout counts. The results README and `results/unshaped/COMMIT_daniela.txt` supply the common DQN code version; Q-learning summaries additionally contain per-run commit and file hashes.

## Reproducing the Experiments

The common experiment code version is **`7d84cf04e756bf5e04161c3f6dd0c530cbb14c39`**. Q-learning actually ran at `f4d10db113800dc3a75a9cda5a09ec68031f179a`; its environment, algorithm, and runner match that version byte-for-byte. The later results commits do not change those experiment files.

Use the saved settings as the reference. Q-learning used α=0.1, γ=0.99, and epsilon 1.0→0.05 over 20,000 interactions. DQN used γ=0.99, learning rate 0.0005, batch size 64, replay capacity 100,000, warmup 1,000, target synchronization every 500 learning updates, and the default Double DQN/goal-direction wrappers. Shaped conditions used weight 1.0. Curriculum retains its promotion, review, and stage-epsilon settings described above. All stage and review training steps count toward the budget; promotion-time evaluation interactions are additional and are not counted as training.

Run Q-learning's three final configurations:

```bash
python run_q_learning_experiment.py \
  --steps 250000 --seeds 0 7 42 --alpha 0.1 --gamma 0.99 \
  --epsilon-decay-steps 20000 --evaluation-start 10000 \
  --evaluation-episodes 100 --evaluation-tie-seed 0
```

Run the four DQN conditions for all three seeds (POSIX shell). Change the `reproduction` suffix before another run: **DQN reuses named folders and can overwrite outputs**, unlike Q-learning's timestamped runner.

```bash
for seed in 0 7 42; do
  python train.py --mode direct --stage 5 --no-shaping --total-steps 250000 \
    --seed "$seed" --eval-episodes 100 --name "direct5_plain_seed${seed}_reproduction"
  python train.py --mode curriculum --no-shaping --total-steps 250000 \
    --seed "$seed" --eval-episodes 100 --name "curriculum_plain_seed${seed}_reproduction"
  python train.py --mode direct --stage 5 --total-steps 250000 \
    --seed "$seed" --eval-episodes 100 --name "direct5_shaped_seed${seed}_reproduction"
  python train.py --mode curriculum --total-steps 250000 \
    --seed "$seed" --eval-episodes 100 --name "curriculum_shaped_seed${seed}_reproduction"
done
```

DQN evaluation seeds default to 10000–10099; its CLI does not expose an evaluation seed argument. Curriculum mode performs promotion checks during training and evaluates the final model across all five stages. Direct mode evaluates the final model on its selected stage. Our final cross-method comparison uses the Stage 5 result under the top-level `evaluation` field, not `best.evaluation`. Reaching Stage 5 before the budget expires is not guaranteed by the curriculum.

Fixed seeds support repeatable layouts and action sampling, but software versions, hardware, and PyTorch behavior can affect reproduction. Do not expect identical neural-network results across platforms. The environment does not check every randomized layout for battery-aware feasibility during reset. Final summaries are endpoint measurements; use the training CSVs for learning curves and do not tune against the shared final evaluation layouts.

## Repository Structure

| Path | Purpose |
|---|---|
| [warehouse_env.py](warehouse_env.py) | Five-stage Gymnasium environment |
| [q_learning.py](q_learning.py) | Dense Stage 1–2 and sparse Stage 5 Q-learning |
| [run_q_learning_experiment.py](run_q_learning_experiment.py) | Exact-budget runs, table saving, and read-only evaluation |
| [dqn_agent.py](dqn_agent.py) | DQN/Double DQN networks and updates |
| [replay_buffer.py](replay_buffer.py) | Experience replay |
| [curriculum.py](curriculum.py), [train.py](train.py) | Promotion rules and direct/curriculum training |
| [reward_shaping.py](reward_shaping.py), [wrappers.py](wrappers.py) | Potential shaping, scaling, and direction features |
| [metrics_logger.py](metrics_logger.py) | Episode metrics and rolling statistics |
| [sanity_check.py](sanity_check.py) | Optional Stage 1 and CartPole training checks |
| `test_*.py` | Environment, learning, replay, curriculum, shaping, and logging tests |
| [requirements.txt](requirements.txt) | Python dependencies |
| [results/](results/) | Committed final summaries and training CSVs |

The environment and Q-learning baseline were developed by Vianey Martinez; DQN and curriculum training by Daniela Castro Enriquez; replay, reward shaping, and metrics by Aadvika Pandey. The team integrated and tested the components together.
