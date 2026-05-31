from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from .common import moving_average


PLOT_COLORS: dict[str, str] = {
    "random": "#4C78A8",
    "q_learning": "#F58518",
    "policy_iteration": "#E45756",
    "dqn": "#72B7B2",
    "ppo": "#54A24B",
}


def _ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _normalize_key(name: str) -> str:
    return name.lower().replace("-", "_").replace(" ", "_")


def _pick_color(name: str, index: int) -> str:
    key = _normalize_key(name)
    if key in PLOT_COLORS:
        return PLOT_COLORS[key]

    for token, color in PLOT_COLORS.items():
        if token in key:
            return color

    palette_fallback = ["#4C78A8", "#F58518", "#E45756", "#72B7B2", "#54A24B", "#B279A2"]
    return palette_fallback[index % len(palette_fallback)]


def plot_state_visitation_and_reward_sparsity(
    visited_states: list[int],
    reward_max_by_state: np.ndarray,
    output_path: str | Path,
    state_survived: int,
    state_died: int,
) -> None:
    """Plot state visitation histogram and reward sparsity."""
    clinical_states = [s for s in visited_states if s not in (state_survived, state_died)]
    output_file = _ensure_parent(output_path)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].hist(clinical_states, bins=60, color=PLOT_COLORS["random"], edgecolor="none", alpha=0.8)
    axes[0].set_xlabel("State index (0-713 = clinical)")
    axes[0].set_ylabel("Visit count")
    axes[0].set_title("State visitation under random policy", fontweight="bold")

    axes[1].bar(range(reward_max_by_state.shape[0]), reward_max_by_state, color=PLOT_COLORS["policy_iteration"], width=1.0, alpha=0.8)
    axes[1].set_xlabel("State index")
    axes[1].set_ylabel("max_a R(s,a)")
    axes[1].set_title("Reward sparsity in ICU-Sepsis", fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight")
    plt.show()


def plot_smoothed_return_curve(
    returns: np.ndarray | list[float],
    label: str,
    title: str,
    window: int = 50,
    output_path: str | Path | None = None,
) -> None:
    """Plot a single smoothed return curve with shared project styling."""
    returns_arr = np.asarray(returns, dtype=float)
    smooth = moving_average(returns_arr, window=window)

    plt.figure(figsize=(10, 4))
    plt.plot(smooth, linewidth=2.2, color=_pick_color(label, 0), label=f"{label} moving avg ({window})")
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(_ensure_parent(output_path), bbox_inches="tight")
    plt.show()


def plot_return_and_survival_curve(
    returns: np.ndarray | list[float],
    label: str,
    title: str,
    window: int = 50,
    output_path: str | Path | None = None,
) -> None:
    """Plot smoothed return and cumulative survival rate in one figure."""
    returns_arr = np.asarray(returns, dtype=float)
    if returns_arr.size == 0:
        return

    smooth_returns = moving_average(returns_arr, window=window)
    survival_curve = (np.cumsum(returns_arr > 0.0) / np.arange(1, returns_arr.size + 1)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    color = _pick_color(label, 0)

    axes[0].plot(smooth_returns, linewidth=2.2, color=color)
    axes[0].set_title("Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Smoothed return")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(survival_curve, linewidth=2.2, color=color)
    axes[1].set_title("Survival Rate")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Survival rate (%)")
    axes[1].grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(title)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(_ensure_parent(output_path), bbox_inches="tight")
    plt.show()


def plot_return_curves_comparison(
    curves: Mapping[str, np.ndarray | list[float]],
    title: str,
    window: int = 50,
    output_path: str | Path | None = None,
) -> None:
    """Plot multiple smoothed return curves in a single figure with shared styling."""
    plt.figure(figsize=(10, 4))
    for idx, (label, values) in enumerate(curves.items()):
        smooth = moving_average(np.asarray(values, dtype=float), window=window)
        plt.plot(smooth, linewidth=2.2, label=f"{label} (moving avg {window})", color=_pick_color(label, idx))

    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Smoothed return")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    if output_path is not None:
        plt.savefig(_ensure_parent(output_path), bbox_inches="tight")
    plt.show()


def plot_metric_bars(
    labels: list[str],
    values: list[float],
    output_path: str | Path,
    title: str,
    ylabel: str,
    colors: list[str] | None = None,
    color_legend: Mapping[str, str] | None = None,
) -> None:
    """Bar chart helper used by the comparison notebook."""
    output_file = _ensure_parent(output_path)

    if colors is not None and len(colors) != len(labels):
        raise ValueError("colors must have the same length as labels")

    plt.figure(figsize=(10, 5))
    bar_colors = colors if colors is not None else [_pick_color(label, i) for i, label in enumerate(labels)]
    bars = plt.bar(labels, values, color=bar_colors)
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.3f}", ha="center", va="bottom")

    plt.title(title)
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle=":", alpha=0.5)
    if color_legend:
        legend_handles = [Patch(facecolor=color, label=label) for label, color in color_legend.items()]
        plt.legend(handles=legend_handles, title="Problem type")
    plt.savefig(output_file, bbox_inches="tight")
    plt.show()


def plot_return_curve(
    returns: np.ndarray | list[float],
    output_path: str | Path,
    title: str,
    window: int = 100,
) -> None:
    """Backward-compatible wrapper for single return curve plotting."""
    plot_smoothed_return_curve(
        returns=returns,
        label="return",
        title=title,
        window=window,
        output_path=output_path,
    )


