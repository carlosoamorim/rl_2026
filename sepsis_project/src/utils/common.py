from __future__ import annotations

from typing import Callable

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set NumPy RNG seed for reproducible notebook experiments."""
    np.random.seed(seed)


def moving_average(values: np.ndarray | list[float], window: int = 100) -> np.ndarray:
    """Compute moving average used by training-curve plots."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    window = max(1, min(window, arr.size))
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(arr, kernel, mode="valid")


def run_random_baseline(
    env_factory: Callable[[], object],
    n_episodes: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Run random-policy baseline and return episode returns and lengths."""
    rng = np.random.default_rng(seed)
    env = env_factory()
    returns: list[float] = []
    lengths: list[int] = []

    try:
        for _ in range(n_episodes):
            obs, _ = env.reset(seed=int(rng.integers(0, 100_000)))
            done = False
            total_reward = 0.0
            step_count = 0

            while not done:
                obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
                total_reward += float(reward)
                step_count += 1
                done = bool(terminated or truncated)

            returns.append(total_reward)
            lengths.append(step_count)
    finally:
        env.close()

    return np.asarray(returns, dtype=float), np.asarray(lengths, dtype=int)


def evaluate_discrete_policy_detailed(
    env_factory: Callable[[], object],
    policy: np.ndarray,
    n_episodes: int = 1000,
    seed: int = 42,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate deterministic discrete policy and return summary plus per-episode arrays."""
    rng = np.random.default_rng(seed)
    env = env_factory()
    returns: list[float] = []
    lengths: list[int] = []

    try:
        for _ in range(n_episodes):
            state, _ = env.reset(seed=int(rng.integers(0, 1_000_000)))
            done = False
            total_reward = 0.0
            steps = 0

            while not done:
                action = int(policy[int(state)])
                state, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                total_reward += float(reward)
                steps += 1

            returns.append(total_reward)
            lengths.append(steps)
    finally:
        env.close()

    returns_np = np.asarray(returns, dtype=float)
    lengths_np = np.asarray(lengths, dtype=float)
    survival_rate = float(np.mean(returns_np > 0.0) * 100.0)
    mean_return = float(np.mean(returns_np)) if returns else 0.0

    return survival_rate, mean_return, returns_np, lengths_np


def train_tabular_q_learning(
    env_factory: Callable[[], object],
    n_states: int,
    n_actions: int,
    episodes: int = 5000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon: float = 0.2,
    epsilon_end: float | None = None,
    epsilon_decay_fraction: float | None = None,
    seed: int = 42,
    progress_every: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Train Q-learning on any discrete-state/discrete-action environment."""
    q_table = np.zeros((n_states, n_actions), dtype=float)
    rewards_history: list[float] = []
    rng = np.random.default_rng(seed)
    env = env_factory()

    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=int(rng.integers(0, 100_000)))
            done = False
            total_reward = 0.0

            if epsilon_end is None or epsilon_decay_fraction is None or epsilon_decay_fraction <= 0.0:
                epsilon_current = float(epsilon)
            else:
                decay_episodes = max(1, int(episodes * float(epsilon_decay_fraction)))
                progress = min(float(episode) / float(decay_episodes), 1.0)
                epsilon_current = float(epsilon) + progress * (float(epsilon_end) - float(epsilon))

            while not done:
                if rng.random() < epsilon_current:
                    action = env.action_space.sample()
                else:
                    action = int(np.argmax(q_table[int(state)]))

                next_state, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                best_next_value = np.max(q_table[int(next_state)]) if not terminated else 0.0
                td_target = float(reward) + gamma * float(best_next_value)
                q_table[int(state), int(action)] += alpha * (td_target - q_table[int(state), int(action)])

                state = next_state
                total_reward += float(reward)

            rewards_history.append(total_reward)

            if progress_every > 0 and (episode + 1) % progress_every == 0:
                print(
                    f"Episode {episode + 1}/{episodes} | Mean(100): {np.mean(rewards_history[-100:]):.4f} "
                    f"| epsilon={epsilon_current:.4f}"
                )
    finally:
        env.close()

    return q_table, np.asarray(rewards_history, dtype=float)


def run_policy_iteration(
    transition_matrix: np.ndarray,
    reward_matrix: np.ndarray,
    gamma: float = 0.99,
    theta: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Run classic Policy Iteration for a finite MDP."""
    n_states, _, _ = transition_matrix.shape
    values = np.zeros(n_states, dtype=float)
    policy = np.zeros(n_states, dtype=int)

    expected_reward = np.sum(transition_matrix * reward_matrix, axis=2) if reward_matrix.ndim == 3 else reward_matrix

    while True:
        while True:
            p_pi = transition_matrix[np.arange(n_states), policy]
            r_pi = expected_reward[np.arange(n_states), policy]
            new_values = r_pi + gamma * (p_pi @ values)
            if np.max(np.abs(new_values - values)) < theta:
                values = new_values
                break
            values = new_values

        q_values = expected_reward + gamma * (transition_matrix @ values)
        new_policy = np.argmax(q_values, axis=1)
        if np.array_equal(new_policy, policy):
            break
        policy = new_policy

    return policy, values


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def run_clinical_random_baseline(
    env_factory: Callable[[], object],
    n_episodes: int = 1000,
    seed: int = 42,
) -> dict[str, float | list[float]]:
    """Evaluate random policy in Config B and split metrics by wrapper conditions."""
    rng = np.random.default_rng(seed)
    env = env_factory()

    all_returns: list[float] = []
    all_survival_flags: list[float] = []
    noisy_returns: list[float] = []
    clean_returns: list[float] = []
    missing_returns: list[float] = []
    no_missing_returns: list[float] = []
    acute_episodes = 0

    try:
        for _ in range(n_episodes):
            obs, info = env.reset(seed=int(rng.integers(0, 100_000)))
            done = False
            total_reward = 0.0

            is_noisy = bool(info.get("noisy_episode", False))
            has_missing = info.get("missing_features") is not None
            had_acute_event = False

            while not done:
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                total_reward += float(reward)
                if bool(info.get("acute_event", False)):
                    had_acute_event = True
                done = bool(terminated or truncated)

            all_returns.append(total_reward)
            all_survival_flags.append(1.0 if total_reward > 0.0 else 0.0)
            if is_noisy:
                noisy_returns.append(total_reward)
            else:
                clean_returns.append(total_reward)

            if has_missing:
                missing_returns.append(total_reward)
            else:
                no_missing_returns.append(total_reward)

            if had_acute_event:
                acute_episodes += 1
    finally:
        env.close()

    all_returns_np = np.asarray(all_returns, dtype=float)
    survival_rate = float(np.mean(all_returns_np > 0.0) * 100.0) if all_returns else 0.0

    return {
        "mean_return": float(np.mean(all_returns_np)) if all_returns else 0.0,
        "survival_rate_pct": survival_rate,
        "eval_returns": [float(x) for x in all_returns],
        "eval_survival_flags": [float(x) for x in all_survival_flags],
        "noisy_mean_return": _safe_mean(noisy_returns),
        "clean_mean_return": _safe_mean(clean_returns),
        "missing_mean_return": _safe_mean(missing_returns),
        "no_missing_mean_return": _safe_mean(no_missing_returns),
        "acute_event_rate_pct": (acute_episodes / float(n_episodes)) * 100.0,
    }
