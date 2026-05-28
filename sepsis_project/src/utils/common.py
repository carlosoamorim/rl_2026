from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class ClinicalBaselineSummary:
    """Structured output from random baseline evaluation in Config B."""

    mean_return: float
    survival_rate_pct: float
    noisy_mean_return: float
    clean_mean_return: float
    missing_mean_return: float
    no_missing_mean_return: float
    acute_event_rate_pct: float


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


def evaluate_tabular_policy(
    env_factory: Callable[[], object],
    policy: np.ndarray,
    n_episodes: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Evaluate a deterministic tabular policy in a discrete-state environment."""
    rng = np.random.default_rng(seed)
    env = env_factory()
    survivals = 0
    returns: list[float] = []

    try:
        for _ in range(n_episodes):
            state, _ = env.reset(seed=int(rng.integers(0, 100_000)))
            done = False
            total_reward = 0.0
            terminal_reward = 0.0

            while not done:
                action = int(policy[int(state)])
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                terminal_reward = float(reward)
                done = bool(terminated or truncated)

            if terminal_reward > 0.0:
                survivals += 1
            returns.append(total_reward)
    finally:
        env.close()

    survival_rate_pct = (survivals / float(n_episodes)) * 100.0
    mean_return = float(np.mean(returns)) if returns else 0.0
    return survival_rate_pct, mean_return


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def run_clinical_random_baseline(
    env_factory: Callable[[], object],
    n_episodes: int = 1000,
    seed: int = 42,
) -> ClinicalBaselineSummary:
    """Evaluate random policy in Config B and split metrics by wrapper conditions."""
    rng = np.random.default_rng(seed)
    env = env_factory()

    all_returns: list[float] = []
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

    return ClinicalBaselineSummary(
        mean_return=float(np.mean(all_returns_np)) if all_returns else 0.0,
        survival_rate_pct=survival_rate,
        noisy_mean_return=_safe_mean(noisy_returns),
        clean_mean_return=_safe_mean(clean_returns),
        missing_mean_return=_safe_mean(missing_returns),
        no_missing_mean_return=_safe_mean(no_missing_returns),
        acute_event_rate_pct=(acute_episodes / float(n_episodes)) * 100.0,
    )
