import numpy as np

from warehouse_env import WarehouseEnv


def get_state(observation):
    """Use the raw warehouse observation from Stage 1 or 2."""
    return int(observation[0]), int(observation[1]), int(observation[6])


def initialize_q_table():
    return np.zeros((10, 10, 2, 4), dtype=np.float64)


def choose_action(state, q_table, rng, epsilon=0.2):
    if not 0 <= epsilon <= 1:
        raise ValueError("Epsilon must be between 0 and 1.")

    if rng.random() < epsilon:
        return int(rng.integers(4))

    values = q_table[state]
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def update_q_value(q_table, state, action, reward, next_state,
                   terminated, truncated=False, alpha=0.1, gamma=0.99):
    if not 0 <= alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("Alpha and gamma must be between 0 and 1.")

    # Timeouts still bootstrap. Only a terminal delivery removes future value.
    future_value = 0.0 if terminated else q_table[next_state].max()
    target = reward + gamma * future_value
    previous_value = q_table[state][action]
    q_table[state][action] += alpha * (target - previous_value)
    return float(q_table[state][action])


def train(env, episodes=500, seed=0, alpha=0.1, gamma=0.99, epsilon=0.2):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("Episodes must be a positive integer.")
    if not 0 <= alpha <= 1 or not 0 <= gamma <= 1 or not 0 <= epsilon <= 1:
        raise ValueError("Alpha, gamma, and epsilon must be between 0 and 1.")

    q_table = initialize_q_table()
    rng = np.random.default_rng(seed)
    results = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state = get_state(obs)
        total_reward, steps = 0, 0
        while True:
            action = choose_action(state, q_table, rng, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = get_state(obs)
            update_q_value(q_table, state, action, reward, next_state,
                           terminated, truncated, alpha, gamma)
            state = next_state
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break
        results.append({"delivered": info["delivered"], "reward": total_reward,
                        "steps": steps, "terminated": terminated, "truncated": truncated})
    return q_table, results


def evaluate(env, q_table, episodes=20, seed=0):
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("Episodes must be a positive integer.")

    rng = np.random.default_rng(seed)
    results = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state = get_state(obs)
        total_reward, steps = 0, 0
        while True:
            action = choose_action(state, q_table, rng, epsilon=0)
            obs, reward, terminated, truncated, info = env.step(action)
            state = get_state(obs)
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break
        results.append({"delivered": info["delivered"], "reward": total_reward,
                        "steps": steps, "terminated": terminated, "truncated": truncated})
    return {
        "episodes": results,
        "success_rate": sum(result["delivered"] for result in results) / episodes,
        "average_reward": sum(result["reward"] for result in results) / episodes,
        "average_steps": sum(result["steps"] for result in results) / episodes,
    }


def get_stage5_state(observation):
    """Build a key from the raw Stage 5 observation, before scaling."""
    obstacle_map = observation[107:207]
    obstacles = tuple(sorted(
        (int(cell) // 10, int(cell) % 10, int(obstacle_map[cell]))
        for cell in np.flatnonzero(obstacle_map)
    ))
    return tuple(int(value) for value in observation[:7]) + (int(observation[207]), obstacles)


def initialize_sparse_q_table():
    return {}


def get_sparse_q_values(state, q_table, create=False):
    if state not in q_table:
        if not create:
            return np.zeros(4, dtype=np.float64)
        q_table[state] = np.zeros(4, dtype=np.float64)
    return q_table[state]


def choose_sparse_action(state, q_table, rng, epsilon=0.2):
    if not 0 <= epsilon <= 1:
        raise ValueError("Epsilon must be between 0 and 1.")
    if rng.random() < epsilon:
        return int(rng.integers(4))

    values = get_sparse_q_values(state, q_table)
    best_actions = np.flatnonzero(values == values.max())
    return int(rng.choice(best_actions))


def update_sparse_q_value(q_table, state, action, reward, next_state,
                          terminated, truncated=False, alpha=0.1, gamma=0.99):
    if not 0 <= alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("Alpha and gamma must be between 0 and 1.")

    values = get_sparse_q_values(state, q_table, create=True)
    # Delivery and battery depletion are terminal; timeouts still bootstrap.
    future_value = 0.0 if terminated else get_sparse_q_values(next_state, q_table).max()
    target = reward + gamma * future_value
    values[action] += alpha * (target - values[action])
    return float(values[action])


def stage5_epsilon(step, decay_steps=20000):
    if step < 0 or type(decay_steps) is not int or decay_steps <= 0:
        raise ValueError("Step must be nonnegative and decay_steps a positive integer.")
    return max(0.05, 1.0 - 0.95 * step / decay_steps)


def _summarize_stage5(results):
    completed = [result for result in results if not result.get("partial", False)]
    successful_steps = [result["steps"] for result in completed if result["delivered"]]
    count = len(completed)
    return {
        "episodes": results,
        "completed_episodes": count,
        "partial_episodes": len(results) - count,
        "environment_steps": sum(result["steps"] for result in results),
        "deliveries": len(successful_steps),
        "battery_failures": sum(result["battery_depleted"] for result in completed),
        "timeouts": sum(result["truncated"] for result in completed),
        "success_rate": len(successful_steps) / count if count else None,
        "average_reward": sum(result["reward"] for result in completed) / count if count else None,
        "average_steps": sum(result["steps"] for result in completed) / count if count else None,
        "steps_per_successful_delivery": (
            sum(successful_steps) / len(successful_steps) if successful_steps else None
        ),
        "charging_visits": sum(result["charging_visits"] for result in results),
    }


def train_stage5(episodes=None, seed=0, alpha=0.1, gamma=0.99, epsilon_decay_steps=20000,
                 max_environment_steps=None):
    if episodes is None and max_environment_steps is None:
        raise ValueError("Provide episodes or max_environment_steps.")
    if episodes is not None and max_environment_steps is not None:
        raise ValueError("Choose episodes or max_environment_steps, not both.")
    if episodes is not None and (type(episodes) is not int or episodes <= 0):
        raise ValueError("Episodes must be a positive integer.")
    if max_environment_steps is not None and (
            type(max_environment_steps) is not int or max_environment_steps <= 0):
        raise ValueError("max_environment_steps must be a positive integer.")
    if not 0 <= alpha <= 1 or not 0 <= gamma <= 1:
        raise ValueError("Alpha and gamma must be between 0 and 1.")
    stage5_epsilon(0, epsilon_decay_steps)

    env = WarehouseEnv(stage=5)
    q_table = initialize_sparse_q_table()
    rng = np.random.default_rng(seed)
    results = []
    environment_steps = 0
    episode = 0
    while True:
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state = get_stage5_state(obs)
        charger = tuple(int(value) for value in obs[209:211])
        total_reward, steps, charging_visits = 0, 0, 0
        while True:
            epsilon = stage5_epsilon(environment_steps, epsilon_decay_steps)
            action = choose_sparse_action(state, q_table, rng, epsilon)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = get_stage5_state(obs)
            update_sparse_q_value(q_table, state, action, reward, next_state,
                                  terminated, truncated, alpha, gamma)
            # Staying on the charger is not a new visit.
            charging_visits += state[:2] != charger and next_state[:2] == charger
            state = next_state
            total_reward += reward
            steps += 1
            environment_steps += 1
            budget_reached = (max_environment_steps is not None
                              and environment_steps >= max_environment_steps)
            if terminated or truncated or budget_reached:
                break
        results.append({"delivered": info["delivered"], "battery_depleted": info["battery_depleted"],
                        "terminated": terminated, "truncated": truncated,
                        "partial": not (terminated or truncated),
                        "reward": total_reward, "steps": steps, "charging_visits": charging_visits,
                        "q_table_states": len(q_table)})
        episode += 1
        if budget_reached or (episodes is not None and episode >= episodes):
            break
    env.close()
    summary = _summarize_stage5(results)
    summary["q_table_states"] = len(q_table)
    summary["final_epsilon"] = stage5_epsilon(environment_steps, epsilon_decay_steps)
    summary["requested_environment_steps"] = max_environment_steps
    summary["stop_reason"] = "step_budget" if max_environment_steps is not None else "episode_limit"
    return q_table, summary


def evaluate_stage5(q_table, evaluation_seeds, seed=0):
    evaluation_seeds = tuple(evaluation_seeds)
    if not evaluation_seeds:
        raise ValueError("Provide at least one evaluation seed.")

    env = WarehouseEnv(stage=5)
    rng = np.random.default_rng(seed)
    results = []
    unseen_states = 0
    for layout_seed in evaluation_seeds:
        obs, _ = env.reset(seed=layout_seed)
        state = get_stage5_state(obs)
        charger = tuple(int(value) for value in obs[209:211])
        total_reward, steps, charging_visits = 0, 0, 0
        while True:
            unseen_states += state not in q_table
            action = choose_sparse_action(state, q_table, rng, epsilon=0)
            obs, reward, terminated, truncated, info = env.step(action)
            next_state = get_stage5_state(obs)
            charging_visits += state[:2] != charger and next_state[:2] == charger
            state = next_state
            total_reward += reward
            steps += 1
            if terminated or truncated:
                break
        results.append({"delivered": info["delivered"], "battery_depleted": info["battery_depleted"],
                        "terminated": terminated, "truncated": truncated,
                        "reward": total_reward, "steps": steps, "charging_visits": charging_visits})
    env.close()
    summary = _summarize_stage5(results)
    summary["unseen_state_fraction"] = unseen_states / summary["environment_steps"]
    summary["q_table_states"] = len(q_table)
    summary["evaluation_seeds"] = evaluation_seeds
    return summary
