import numpy as np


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
