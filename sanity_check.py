"""
Phase 1 sanity checks: does the DQN actually learn?

    python sanity_check.py stage1     # warehouse Stage 1 (about 1 minute)
    python sanity_check.py cartpole   # CartPole-v1 benchmark (a few minutes)

Stage 1 passes when the greedy policy delivers with the optimal route:
8 moves for a return of +13 (seven -1 moves, then +20 on delivery).

CartPole passes when the greedy policy averages at least 100 out of 500.
A random policy averages about 22, so 100 shows the agent is clearly
learning on a problem DQN is known to handle. A failure there points to a
bug in the agent rather than in the warehouse environment. This short run
does not fully solve CartPole (500); plain DQN tends to oscillate there
without longer training and tuning.

This uses a minimal training loop. The full loop with seeds, logging, and
the curriculum belongs in train.py (Phase 2).
"""

import sys

import gymnasium as gym
import numpy as np

from dqn_agent import DQNAgent, EpsilonSchedule
from replay_buffer import ReplayBuffer
from warehouse_env import WarehouseEnv
from wrappers import ScaleObservation


def train(env, agent, episodes, batch_size=64, warmup=500, buffer_size=50_000, log_every=25):
    buffer = ReplayBuffer(buffer_size)
    returns, step = [], 0
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        episode_return, done = 0.0, False
        while not done:
            action = agent.select_action(state, step)
            next_state, reward, terminated, truncated, _ = env.step(action)
            buffer.push(state, action, reward, next_state, terminated, truncated)
            state = next_state
            episode_return += reward
            step += 1
            done = terminated or truncated
            if len(buffer) >= warmup:
                agent.learn(buffer.sample(batch_size))
        returns.append(episode_return)
        if episode % log_every == 0:
            print(f"episode {episode:4d} | mean return (last {log_every}) "
                  f"{np.mean(returns[-log_every:]):8.1f} | epsilon {agent.epsilon.value(step):.2f}")
    return returns


def evaluate(env, agent, episodes):
    returns, lengths = [], []
    for _ in range(episodes):
        state, _ = env.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.select_action(state, greedy=True))
            total, steps, done = total + reward, steps + 1, terminated or truncated
        returns.append(total)
        lengths.append(steps)
    return float(np.mean(returns)), float(np.mean(lengths))


def stage1(seed=0):
    env = ScaleObservation(WarehouseEnv(stage=1))
    env.reset(seed=seed)
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        learning_rate=1e-3,
        gamma=0.99,
        target_update_every=250,
        epsilon=EpsilonSchedule(1.0, 0.05, 8_000),
        seed=seed,
    )
    train(env, agent, episodes=200)
    mean_return, mean_steps = evaluate(env, agent, episodes=1)  # Stage 1 is deterministic
    passed = mean_return == 13 and mean_steps == 8
    print(f"\nGreedy policy: return {mean_return:+.0f} in {mean_steps:.0f} steps "
          f"(optimal: +13 in 8) -> {'PASS' if passed else 'FAIL'}")
    return passed


def cartpole(seed=0):
    env = gym.make("CartPole-v1")
    env.reset(seed=seed)
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        n_actions=env.action_space.n,
        learning_rate=5e-4,
        gamma=0.99,
        target_update_every=500,
        epsilon=EpsilonSchedule(1.0, 0.02, 10_000),
        seed=seed,
    )
    train(env, agent, episodes=300, warmup=1_000)
    mean_return, _ = evaluate(env, agent, episodes=10)
    passed = mean_return >= 100
    print(f"\nGreedy policy: mean return {mean_return:.1f} over 10 episodes "
          f"(random ~22, target >= 100, max 500) -> {'PASS' if passed else 'FAIL'}")
    return passed


if __name__ == "__main__":
    checks = {"stage1": stage1, "cartpole": cartpole}
    name = sys.argv[1] if len(sys.argv) > 1 else "stage1"
    if name not in checks:
        sys.exit(f"Usage: python sanity_check.py [{' | '.join(checks)}]")
    sys.exit(0 if checks[name]() else 1)