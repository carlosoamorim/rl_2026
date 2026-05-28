from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .common import moving_average


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_config_a_env_exploration(
    visited_states: list[int],
    reward_max_by_state: np.ndarray,
    output_path: str | Path,
    state_survived: int,
    state_died: int,
) -> None:
    """Plot visitation histogram and reward sparsity for Config A."""
    clinical_states = [s for s in visited_states if s not in (state_survived, state_died)]
    output_file = _ensure_parent(output_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].hist(clinical_states, bins=60, color="steelblue", edgecolor="none", alpha=0.8)
    axes[0].set_xlabel("State index (0-713 = clinical)")
    axes[0].set_ylabel("Visit count")
    axes[0].set_title("State visitation under random policy", fontweight="bold")

    axes[1].bar(range(reward_max_by_state.shape[0]), reward_max_by_state, color="tomato", width=1.0, alpha=0.8)
    axes[1].set_xlabel("State index")
    axes[1].set_ylabel("max_a R(s,a)")
    axes[1].set_title("Reward sparsity in ICU-Sepsis", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight")
    plt.show()


def plot_config_a_comparison(
    q_rewards: np.ndarray | list[float],
    pi_mean_return: float,
    output_path: str | Path,
    window: int = 100,
) -> None:
    """Plot Q-learning training trend against Policy Iteration performance."""
    smooth_rewards = moving_average(np.asarray(q_rewards, dtype=float), window=window)
    output_file = _ensure_parent(output_path)

    plt.figure(figsize=(12, 6))
    plt.plot(smooth_rewards, label="Q-Learning (train)", color="tab:blue", alpha=0.75)
    plt.axhline(
        y=pi_mean_return,
        color="tab:red",
        linestyle="--",
        label=f"Policy Iteration ({pi_mean_return:.3f})",
    )
    plt.title("Config A: Q-Learning vs Policy Iteration")
    plt.xlabel("Episode")
    plt.ylabel("Average reward")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.savefig(output_file, bbox_inches="tight")
    plt.show()


def plot_return_curve(
    returns: np.ndarray | list[float],
    output_path: str | Path,
    title: str,
    window: int = 100,
) -> None:
    """Generic smoothed return curve."""
    returns_arr = np.asarray(returns, dtype=float)
    smooth = moving_average(returns_arr, window=window)
    output_file = _ensure_parent(output_path)

    plt.figure(figsize=(11, 5))
    plt.plot(smooth, color="tab:green", linewidth=2)
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Smoothed return")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.savefig(output_file, bbox_inches="tight")
    plt.show()


def plot_metric_bars(
    labels: list[str],
    values: list[float],
    output_path: str | Path,
    title: str,
    ylabel: str,
) -> None:
    """Bar chart helper used by the comparison notebook."""
    output_file = _ensure_parent(output_path)

    plt.figure(figsize=(10, 5))
    bars = plt.bar(labels, values, color=["#2b8cbe", "#f16913", "#31a354", "#756bb1"][: len(labels)])
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.3f}", ha="center", va="bottom")

    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle=":", alpha=0.5)
    plt.savefig(output_file, bbox_inches="tight")
    plt.show()
