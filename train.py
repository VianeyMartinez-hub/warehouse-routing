"""
This is the DQN training loop.

Connects the following pieces:
    warehouse_env.py   the warehouse (Stages 1-5)
    dqn_agent.py       Q-network, epsilon-greedy, target network
    replay_buffer.py   experience replay
    reward_shaping.py  potential-based shaping (through wrappers.PotentialShaping)
    metrics_logger.py  rolling success rate (through curriculum.Curriculum)
    curriculum.py      when to move from one stage to the next

Two training modes, so the curriculum can be compared against a baseline:

    python train.py --mode curriculum              # Stages 1 -> 5
    python train.py --mode direct --stage 5        # straight to Stage 5

Add --no-shaping to turn reward shaping off. Add --total-steps 250000 to use a
fixed step budget (the same as the Q-learning baseline) instead of --episodes. Each run writes to runs/<name>/:
    metrics.csv    one row per training episode
    summary.json   settings, stage history and final greedy evaluation
    model.pt       trained network weights

Returns in the logs and evaluation are always the environment's true reward
(not including the shaping bonus), so shaped and unshaped runs compare fairly.
"""

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np

from curriculum import Curriculum
from dqn_agent import DQNAgent, EpsilonSchedule
from replay_buffer import ReplayBuffer
from warehouse_env import WarehouseEnv
from wrappers import GoalDirection, PotentialShaping, ScaleObservation

CSV_FIELDS = ["episode", "stage", "review", "env_return", "shaped_return", "steps", "delivered",
              "battery_depleted", "truncated", "partial", "epsilon", "mean_loss", "stage_success_rate"]


def make_env(stage, shaping=True, gamma=0.99, shaping_weight=1.0, goal_direction=True):
    """Raw warehouse -> (optional) shaping -> scale to 0-1 -> (optional) goal direction.

    Shaping must come before scaling (it needs raw grid coordinates).
    Goal direction must come after scaling (so its values are between -1 and 1).
    """
    env = WarehouseEnv(stage=stage)
    if shaping:
        env = PotentialShaping(env, gamma=gamma, weight=shaping_weight)
    env = ScaleObservation(env)
    if goal_direction:
        env = GoalDirection(env)
    return env

def evaluate(agent, stage, episodes=100, seed=10_000, goal_direction=True):
    """Greedy (no exploring) test on one stage, without shaping.

    Uses its own seeds (10,000 and up by default), so Stage 3-5 layouts differ
    from the ones seen during training.
    """
    env = make_env(stage, shaping=False, goal_direction=goal_direction)
    returns, lengths, delivery_lengths, battery_fail = [], [], [], 0
    for i in range(episodes):
        state, _ = env.reset(seed=seed + i)
        total, steps, done, info = 0.0, 0, False, {}
        while not done:
            state, reward, terminated, truncated, info = env.step(agent.select_action(state, greedy=True))
            total, steps, done = total + reward, steps + 1, terminated or truncated
        returns.append(total)
        lengths.append(steps)
        if info.get("delivered"):
            delivery_lengths.append(steps)
        battery_fail += bool(info.get("battery_depleted"))
    return {
        "stage": stage,
        "episodes": episodes,
        "success_rate": len(delivery_lengths) / episodes,
        "average_return": float(np.mean(returns)),
        "average_steps": float(np.mean(lengths)),
        "average_steps_per_delivery": float(np.mean(delivery_lengths)) if delivery_lengths else None,
        "battery_failures": battery_fail,
    }


def train(mode="curriculum", stage=5, episodes=4000, seed=0, shaping=True, shaping_weight=1.0, double_dqn=True, goal_direction=True,
          gamma=0.99, learning_rate=5e-4, batch_size=64, buffer_size=100_000, warmup=1_000,
          target_update_every=500, epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=20_000,
          stage_epsilon_start=0.3, stage_epsilon_decay=10_000, window=100, threshold=0.9,
          min_episodes=100, max_episodes_per_stage=1500, eval_episodes=100, promotion_eval_episodes=20, review_prob=0.2,
          out_dir=None, log_every=100, verbose=True, step_budget=None):
    """Train one DQN agent and return (agent, summary).

    Budget: by default training stops after `episodes` episodes. If
    `step_budget` is given, it stops after exactly that many environment steps
    instead (all stages and review episodes count), so DQN gets the same
    budget as the Q-learning baseline. The last episode may be cut short; it is
    logged with partial=1 and does not count toward promotion or the best model.

    mode="curriculum": start at Stage 1 and move up via Curriculum.
    mode="direct":     train only on `stage` for the whole budget.

    On each promotion the replay buffer is kept (older-stage experiences
    help against forgetting) and epsilon jumps back to stage_epsilon_start so
    the robot explores the new walls, obstacles or battery for a while.

    Against forgetting: after the first promotion, each episode has a
    `review_prob` chance of being a review episode on a random finished stage.
    Review episodes train the network but don't count toward promotion.

    Best model: whenever the rolling success rate on the current stage reaches
    a new high (with a full window), the network is copied. At the end, both
    the final and the best network are evaluated, and the best one is saved
    as model_best.pt.
    """
    if mode not in ("curriculum", "direct"):
        raise ValueError("[FAIL] mode must be 'curriculum' or 'direct'.")
    if step_budget is not None and (type(step_budget) is not int or step_budget <= 0):
        raise ValueError("[FAIL] step_budget must be a positive integer.")

    if mode == "curriculum":
        curriculum = Curriculum(window=window, threshold=threshold, min_episodes=min_episodes,
                                max_episodes=max_episodes_per_stage)
    else:
        # A one-stage curriculum never promotes; it just tracks the success rate.
        curriculum = Curriculum(stages=(stage,), window=window, threshold=threshold,
                                min_episodes=min_episodes,
                                max_episodes=max(min_episodes, max_episodes_per_stage))

    # One environment per stage, created the first time it's needed, so review
    # episodes can return to an earlier stage without losing its random layouts.
    envs = {}

    def env_for(stage_number):
        if stage_number not in envs:
            new_env = make_env(stage_number, shaping, gamma, shaping_weight, goal_direction)
            new_env.reset(seed=seed + 1000 * (stage_number - curriculum.stages[0]))
            new_env.action_space.seed(seed)
            envs[stage_number] = new_env
        return envs[stage_number]

    env = env_for(curriculum.stage)
    review_rng = random.Random(seed)  # decides which episodes are reviews

    agent = DQNAgent(state_dim=env.observation_space.shape[0], n_actions=env.action_space.n,
                     learning_rate=learning_rate, gamma=gamma, target_update_every=target_update_every,
                     epsilon=EpsilonSchedule(epsilon_start, epsilon_end, epsilon_decay), seed=seed, double_dqn=double_dqn)
    buffer = ReplayBuffer(buffer_size)

    writer, csv_file = None, None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_file = open(out_dir / "metrics.csv", "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

    stage_step, total_steps, start = 0, 0, time.time()
    best_rate, best_state, best_info = -1.0, None, None
    completed_episodes, partial_episodes = 0, 0
    try:
        episode = 0
        while True:
            # Stop when the budget is used up: steps if total_steps is set, else episodes.
            if step_budget is not None:
                if total_steps >= step_budget:
                    break
            elif episode >= episodes:
                break
            episode += 1
            # Review an earlier stage now and then (curriculum only, after Stage 1).
            finished = curriculum.stages[:curriculum.index]
            review = mode == "curriculum" and bool(finished) and review_rng.random() < review_prob
            episode_stage = review_rng.choice(finished) if review else curriculum.stage
            env = env_for(episode_stage)

            state, info = env.reset()
            env_return, shaped_return, steps, losses, done = 0.0, 0.0, 0, [], False
            terminated = truncated = False

            while not done:
                action = agent.select_action(state, stage_step)
                next_state, reward, terminated, truncated, info = env.step(action)
                buffer.push(state, action, reward, next_state, terminated, truncated)

                state = next_state
                shaped_return += reward
                env_return += info.get("env_reward", reward)
                steps += 1
                stage_step += 1
                total_steps += 1
                done = terminated or truncated

                if len(buffer) >= max(warmup, batch_size):
                    losses.append(agent.learn(buffer.sample(batch_size)))

                if step_budget is not None and total_steps >= step_budget:
                    break  # budget used up mid-episode; this episode is partial

            partial = not done
            if partial:
                partial_episodes += 1
            else:
                completed_episodes += 1
            delivered = bool(info.get("delivered"))
            row = {
                "episode": episode,
                "stage": episode_stage,
                "review": int(review),
                "env_return": round(env_return, 3),
                "shaped_return": round(shaped_return, 3),
                "steps": steps,
                "delivered": int(delivered),
                "battery_depleted": int(bool(info.get("battery_depleted"))),
                "truncated": int(truncated),
                "partial": int(partial),
                "epsilon": round(agent.epsilon.value(stage_step), 4),
                "mean_loss": round(float(np.mean(losses)), 5) if losses else "",
            }
            # Review episodes train the network but don't count toward promotion.
            # A partial (budget-cut) episode isn't a fair success/failure, so it doesn't count either.
            promotion = None if (review or partial) else curriculum.record(env_return, steps, delivered, episode)
            row["stage_success_rate"] = round(curriculum.success_rate(), 3) if not promotion else \
                curriculum.history[-1]["success_rate"]
            if writer:
                writer.writerow(row)

            # Best model: copy the network when the current stage's rolling success
            # reaches a new high over a full window.
            if not review and not partial and not promotion and len(curriculum.logger.recent_episodes) >= window \
                    and curriculum.success_rate() > best_rate:
                best_rate = curriculum.success_rate()
                best_state = copy.deepcopy(agent.q_network.state_dict())
                best_info = {"stage": curriculum.stage, "episode": episode,
                             "training_success_rate": round(best_rate, 3)}

            if episode % log_every == 0:
                if csv_file:
                    csv_file.flush()  # so the CSV can be watched while training runs
            if verbose and episode % log_every == 0:
                print(f"ep {episode:5d} | stage {row['stage']} | success (last {window}) "
                      f"{row['stage_success_rate']:.2f} | return {env_return:7.1f} | "
                      f"eps {row['epsilon']:.2f} | {time.time() - start:5.0f}s", flush=True)

            if promotion:
                done_stage = curriculum.history[-1]
                if verbose:
                    print(f"  -> Stage {done_stage['stage']} {done_stage['reason']} after "
                          f"{done_stage['episodes']} episodes (success {done_stage['success_rate']:.2f}); "
                          f"moving to Stage {curriculum.stage}")
                # Greedy test on every stage finished so far, to catch forgetting early.
                # curriculum.index already points at the NEW stage, so [:index] = finished stages.
                finished = curriculum.stages[:curriculum.index]
                done_stage["evaluation"] = [
                    evaluate(agent, s, episodes=promotion_eval_episodes, goal_direction=goal_direction) for s in finished]
                if verbose:
                    scores = ", ".join(f"Stage {r['stage']} {r['success_rate']:.2f}"
                                       for r in done_stage["evaluation"])
                    print(f"     greedy check: {scores}")
                # Keep a copy of the network as it was when it passed this stage.
                if out_dir is not None:
                    agent.save(out_dir / f"model_after_stage{done_stage['stage']}.pt")

                best_rate, best_state, best_info = -1.0, None, None  # new stage, new best
                agent.epsilon = EpsilonSchedule(stage_epsilon_start, epsilon_end, stage_epsilon_decay)
                stage_step = 0
    finally:
        if csv_file:
            csv_file.close()

    eval_stages = curriculum.stages if mode == "curriculum" else (stage,)
    evaluation = [evaluate(agent, s, episodes=eval_episodes, goal_direction=goal_direction) for s in eval_stages]

    # Evaluate the best network too, then put the final one back.
    if best_state is not None:
        final_state = copy.deepcopy(agent.q_network.state_dict())
        agent.q_network.load_state_dict(best_state)
        best_info["evaluation"] = [evaluate(agent, s, episodes=eval_episodes, goal_direction=goal_direction)
                                   for s in eval_stages]
        if out_dir is not None:
            agent.save(out_dir / "model_best.pt")
        agent.q_network.load_state_dict(final_state)

    summary = {
        "mode": mode,
        "seed": seed,
        "shaping": shaping,
        "double_dqn": double_dqn,
        "goal_direction": goal_direction,
        "episodes": episodes if step_budget is None else None,
        "step_budget": step_budget,
        "total_steps": total_steps,
        "completed_episodes": completed_episodes,
        "partial_episodes": partial_episodes,
        "train_seconds": round(time.time() - start, 1),
        "final_training_stage": curriculum.stage,
        "stage_history": curriculum.history,
        "evaluation": evaluation,
        "best": best_info,
        "settings": {
            "stage": stage, "shaping_weight": shaping_weight, "gamma": gamma,
            "learning_rate": learning_rate, "batch_size": batch_size, "buffer_size": buffer_size,
            "warmup": warmup, "target_update_every": target_update_every,
            "epsilon": [epsilon_start, epsilon_end, epsilon_decay],
            "stage_epsilon": [stage_epsilon_start, epsilon_end, stage_epsilon_decay],
            "window": window, "threshold": threshold, "min_episodes": min_episodes,
            "max_episodes_per_stage": max_episodes_per_stage,
            "promotion_eval_episodes": promotion_eval_episodes,
            "review_prob": review_prob,
        },
    }
    if out_dir is not None:
        agent.save(out_dir / "model.pt")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if verbose:
        print("\nGreedy evaluation (no exploring, no shaping, unseen seeds):")
        for result in evaluation:
            print(f"  Stage {result['stage']}: success {result['success_rate']:.2f} | "
                  f"avg return {result['average_return']:7.2f} | avg steps {result['average_steps']:6.1f}"
                  + (f" | battery failures {result['battery_failures']}" if result["stage"] == 5 else ""))
        if best_info is not None:
            print(f"\nBest network (Stage {best_info['stage']}, episode {best_info['episode']}, "
                  f"training success {best_info['training_success_rate']:.2f}):")
            for result in best_info["evaluation"]:
                print(f"  Stage {result['stage']}: success {result['success_rate']:.2f} | "
                      f"avg return {result['average_return']:7.2f} | avg steps {result['average_steps']:6.1f}")
    return agent, summary


def main():
    parser = argparse.ArgumentParser(description="Train the warehouse DQN agent.")
    parser.add_argument("--mode", choices=["curriculum", "direct"], default="curriculum")
    parser.add_argument("--stage", type=int, default=5, choices=[1, 2, 3, 4, 5],
                        help="Stage for --mode direct (ignored by the curriculum).")
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--total-steps", type=int, default=None,
                        help="Stop after exactly this many environment steps (overrides --episodes).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-shaping", action="store_true")
    parser.add_argument("--no-goal-direction", action="store_true",
                        help="Leave out the 4 goal/charger direction inputs.")
    parser.add_argument("--no-double-dqn", action="store_true", help="Use plain DQN targets instead of Double DQN")
    parser.add_argument("--shaping-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--max-episodes-per-stage", type=int, default=1500)
    parser.add_argument("--review-prob", type=float, default=0.2,
                        help="Chance that a curriculum episode reviews an earlier stage (0 turns it off).")
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--name", default=None, help="Folder name under runs/.")
    args = parser.parse_args()

    shaping = not args.no_shaping
    double_dqn = not args.no_double_dqn
    goal_direction = not args.no_goal_direction
    name = args.name or "_".join([
        args.mode if args.mode == "curriculum" else f"direct{args.stage}",
        "shaped" if shaping else "plain"]
        + ([] if double_dqn else ["nodouble"])
        + ([] if goal_direction else ["nogoal"])
        + [f"seed{args.seed}"])
    train(mode=args.mode, stage=args.stage, episodes=args.episodes, seed=args.seed,
          shaping=shaping, shaping_weight=args.shaping_weight, double_dqn=double_dqn, goal_direction=goal_direction, threshold=args.threshold,
          max_episodes_per_stage=args.max_episodes_per_stage, eval_episodes=args.eval_episodes, review_prob=args.review_prob,
          out_dir=Path("runs") / name, step_budget=args.total_steps)


if __name__ == "__main__":
    main()
