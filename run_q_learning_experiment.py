import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from statistics import mean, stdev
import subprocess
from time import perf_counter

import gymnasium
import numpy as np

from q_learning import train_stage5, evaluate_stage5


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def table_fingerprint(table):
    digest = hashlib.sha256()
    for state, values in table.items():
        digest.update(repr(state).encode())
        digest.update(values.tobytes())
    return len(table), digest.hexdigest()


def load_q_table(path):
    records = json.loads(path.read_text())
    table = {}
    for record in records:
        state = record["state"]
        key = tuple(state[:8]) + (tuple(tuple(item) for item in state[8]),)
        table[key] = np.array(record["q_values"], dtype=np.float64)
    return table


def save_q_table(path, table):
    # Keep insertion order so the reloaded table has the same fingerprint.
    save_json(path, [{"state": state, "q_values": values.tolist()}
                     for state, values in table.items()])
    restored = load_q_table(path)
    if (list(restored) != list(table)
            or any(not np.array_equal(values, restored[state]) for state, values in table.items())
            or table_fingerprint(restored) != table_fingerprint(table)):
        raise RuntimeError("Saved Q-table did not reload with the same states and values.")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run fixed-step Stage 5 Q-learning experiments.")
    parser.add_argument("--steps", type=int, default=250000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 7, 42])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-decay-steps", type=int, default=20000)
    parser.add_argument("--evaluation-start", type=int, default=10000)
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--evaluation-tie-seed", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=root / "runs")
    args = parser.parse_args()
    if min(args.steps, args.epsilon_decay_steps, args.evaluation_episodes) <= 0:
        parser.error("Step budgets, decay steps, and evaluation episodes must be positive.")
    if min(*args.seeds, args.evaluation_start, args.evaluation_tie_seed) < 0:
        parser.error("Seeds must be nonnegative.")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Training seeds must be distinct.")
    if not 0 <= args.alpha <= 1 or not 0 <= args.gamma <= 1:
        parser.error("Alpha and gamma must be between 0 and 1.")

    evaluation_seeds = list(range(args.evaluation_start, args.evaluation_start + args.evaluation_episodes))
    started = datetime.now(timezone.utc)
    output = args.output_root / ("stage5_q_learning_steps_" + started.strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "stage": 5, "training_seeds": args.seeds, "training_step_budget": args.steps,
        "alpha": args.alpha, "gamma": args.gamma, "epsilon_start": 1.0, "epsilon_min": 0.05,
        "epsilon_decay_steps": args.epsilon_decay_steps, "max_episode_steps": 200,
        "evaluation_seeds": evaluation_seeds, "evaluation_epsilon": 0,
        "evaluation_tie_breaking_seed": args.evaluation_tie_seed,
        "rewards": {"movement": -1, "blocked": -2, "delivery": 20,
                    "battery_failure_additional_penalty": -200},
        "environment": {"grid_size": 10, "forklift_start": [0, 0],
                        "walls": [[2, 3], [2, 4], [2, 5]],
                        "randomized_package_and_delivery": True,
                        "moving_obstacles": True, "battery_capacity": 100,
                        "battery_cost_per_action": 4, "charging_station": [4, 4],
                        "automatic_pickup_delivery_and_charging": True,
                        "delivery_and_charging_before_depletion": True},
    }
    source_files = ("warehouse_env.py", "q_learning.py", "run_q_learning_experiment.py")
    save_json(output / "settings.json", {
        "settings": settings, "started_utc": started.isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "tracked_local_changes": subprocess.check_output(
            ["git", "diff", "HEAD", "--name-only"], cwd=root, text=True).splitlines(),
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in source_files},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "gymnasium": gymnasium.__version__},
        "notes": "Episode rates and averages exclude partial episodes. Step and charger totals include them. "
                 "Standard deviations use n-1. Undefined metrics are null (N/A).",
    })
    summary = {"status": "running", "completed_seeds": [], "runs": []}
    save_json(output / "summary.json", summary)
    print(f"Results folder: {output}", flush=True)
    try:
        for seed in args.seeds:
            start = perf_counter()
            table, training = train_stage5(
                seed=seed, alpha=args.alpha, gamma=args.gamma,
                epsilon_decay_steps=args.epsilon_decay_steps, max_environment_steps=args.steps,
            )
            training_seconds = perf_counter() - start
            if training["environment_steps"] != args.steps:
                raise RuntimeError("Training did not use the exact requested step budget.")
            path = output / f"seed_{seed}.json"
            table_path = output / f"seed_{seed}_q_table.json"
            save_q_table(table_path, table)
            result = {"training_seed": seed, "status": "trained", "training": training,
                      "training_seconds": training_seconds,
                      "q_table_file": table_path.name, "q_table_reload_verified": True,
                      "q_table_sha256": table_fingerprint(table)[1]}
            save_json(path, result)
            before = table_fingerprint(table)
            start = perf_counter()
            evaluation = evaluate_stage5(table, evaluation_seeds, seed=args.evaluation_tie_seed)
            evaluation_seconds = perf_counter() - start
            if table_fingerprint(table) != before:
                raise RuntimeError("Evaluation changed the Q-table.")
            metrics = {key: value for key, value in evaluation.items()
                       if key not in ("episodes", "evaluation_seeds")}
            metrics["battery_depletion_rate"] = evaluation["battery_failures"] / args.evaluation_episodes
            metrics["timeout_rate"] = evaluation["timeouts"] / args.evaluation_episodes
            metrics["average_charging_visits"] = evaluation["charging_visits"] / args.evaluation_episodes
            result.update({"status": "complete", "evaluation": evaluation,
                           "evaluation_seconds": evaluation_seconds, "evaluation_metrics": metrics,
                           "evaluation_table_unchanged": True, "q_table_sha256": before[1]})
            save_json(path, result)
            summary["completed_seeds"].append(seed)
            summary["runs"].append({"training_seed": seed, "evaluation_metrics": metrics,
                                    "training_environment_steps": training["environment_steps"],
                                    "training_seconds": training_seconds,
                                    "evaluation_seconds": evaluation_seconds,
                                    "completed_episodes": training["completed_episodes"],
                                    "partial_episodes": training["partial_episodes"],
                                    "q_table_states": len(table)})
            save_json(output / "summary.json", summary)
            print(f"Seed {seed} complete: {training['environment_steps']} training steps, "
                  f"{training['partial_episodes']} partial episode(s).", flush=True)
            del table

        aggregates = {}
        for key in summary["runs"][0]["evaluation_metrics"]:
            values = [run["evaluation_metrics"][key] for run in summary["runs"]
                      if run["evaluation_metrics"][key] is not None]
            aggregates[key] = {"mean": mean(values) if values else None,
                               "sample_std": stdev(values) if len(values) > 1 else None,
                               "defined_runs": len(values)}
        summary.update({"status": "complete", "aggregate_evaluation_metrics": aggregates,
                        "total_training_environment_steps": sum(
                            run["training_environment_steps"] for run in summary["runs"])})
        save_json(output / "summary.json", summary)
    except (Exception, KeyboardInterrupt) as error:
        summary.update({"status": "stopped", "error": repr(error)})
        save_json(output / "summary.json", summary)
        print(f"Run stopped. Available results are preserved in {output}", flush=True)
        raise


if __name__ == "__main__":
    main()
