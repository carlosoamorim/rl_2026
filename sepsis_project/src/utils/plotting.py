from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


PLOT_COLORS: dict[str, str] = {
    "random": "#4C78A8",
    "q_learning": "#F58518",
    "policy_iteration": "#E45756",
    "dqn": "#72B7B2",
    "ppo": "#54A24B",
}

LEARNING_WINDOW = 200
EVAL_WINDOW = 50
RAW_ALPHA = 0.08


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


def _resolve_window(window: int | None, context: str, series_size: int) -> int:
    context_norm = context.strip().lower()
    if context_norm not in {"learning", "evaluation"}:
        raise ValueError("context must be 'learning' or 'evaluation'")

    default_window = LEARNING_WINDOW if context_norm == "learning" else EVAL_WINDOW
    selected = default_window if window is None else int(window)
    return max(1, min(selected, series_size))


def _rolling_mean_full_length(values: np.ndarray, window: int) -> np.ndarray:
    """Return rolling mean preserving input length."""
    if values.size == 0:
        return values

    if window <= 1:
        return values.copy()

    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    rolling = (cumsum[window:] - cumsum[:-window]) / float(window)

    out = np.empty(values.size, dtype=float)
    out[: window - 1] = rolling[0]
    out[window - 1 :] = rolling
    return out


def _focused_ylim(series_list: list[np.ndarray], padding_ratio: float = 0.08) -> tuple[float, float] | None:
    """Return a tight y-axis range that covers observed values with small padding."""
    finite_values = [series[np.isfinite(series)] for series in series_list if series.size > 0]
    finite_values = [series for series in finite_values if series.size > 0]
    if not finite_values:
        return None

    combined = np.concatenate(finite_values)
    lower = float(np.min(combined))
    upper = float(np.max(combined))

    if np.isclose(lower, upper):
        pad = max(abs(lower) * padding_ratio, 1e-3)
    else:
        pad = (upper - lower) * padding_ratio

    return lower - pad, upper + pad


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
    window: int | None = None,
    output_path: str | Path | None = None,
    context: str = "learning",
    raw_alpha: float = RAW_ALPHA,
    show_raw: bool = True,
    focus_ylim: bool = False,
) -> None:
    """Plot return with faint raw history plus a full-length rolling mean."""
    returns_arr = np.asarray(returns, dtype=float)
    if returns_arr.size == 0:
        return

    resolved_window = _resolve_window(window, context, returns_arr.size)
    smooth = _rolling_mean_full_length(returns_arr, resolved_window)
    episodes = np.arange(returns_arr.size)
    color = _pick_color(label, 0)
    focus_series = [smooth]
    if show_raw:
        focus_series.insert(0, returns_arr)
    resolved_ylim = _focused_ylim(focus_series, padding_ratio=0.08) if focus_ylim else None

    plt.figure(figsize=(10, 4))
    if show_raw:
        plt.plot(episodes, returns_arr, linewidth=1.0, color=color, alpha=raw_alpha, label="Raw return")
    plt.plot(episodes, smooth, linewidth=2.4, color=color, label=f"Mean return (window={resolved_window})")
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Return")
    if resolved_ylim is not None:
        plt.ylim(*resolved_ylim)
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
    window: int | None = None,
    output_path: str | Path | None = None,
    survival_flags: np.ndarray | list[float] | None = None,
    context: str = "learning",
    raw_alpha: float = RAW_ALPHA,
    show_raw_return: bool = True,
    return_ylim: tuple[float, float] | None = None,
    focus_ylim: bool = False,
) -> None:
    """Plot return and cumulative survival curve."""
    returns_arr = np.asarray(returns, dtype=float)
    if returns_arr.size == 0:
        return

    resolved_window = _resolve_window(window, context, returns_arr.size)
    smooth_returns = _rolling_mean_full_length(returns_arr, resolved_window)
    episodes = np.arange(returns_arr.size)
    focus_series = [smooth_returns]
    if show_raw_return:
        focus_series.insert(0, returns_arr)
    resolved_ylim = return_ylim or (_focused_ylim(focus_series, padding_ratio=0.08) if focus_ylim else None)

    if survival_flags is None:
        survival_binary = (returns_arr > 0.0).astype(float)
    else:
        survival_binary = np.asarray(survival_flags, dtype=float)
        if survival_binary.size != returns_arr.size:
            raise ValueError("survival_flags must have the same length as returns")
    survival_curve = (np.cumsum(survival_binary) / np.arange(1, returns_arr.size + 1)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    color = _pick_color(label, 0)

    if show_raw_return:
        axes[0].plot(episodes, returns_arr, linewidth=1.0, color=color, alpha=raw_alpha)
    axes[0].plot(episodes, smooth_returns, linewidth=2.4, color=color)
    axes[0].set_title("Return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    if resolved_ylim is not None:
        axes[0].set_ylim(*resolved_ylim)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(episodes, survival_curve, linewidth=2.2, color=color)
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
    window: int | None = None,
    output_path: str | Path | None = None,
    context: str = "evaluation",
    raw_alpha: float = RAW_ALPHA,
    show_raw_background: bool = False,
    return_ylim: tuple[float, float] | None = None,
    focus_ylim: bool = False,
) -> None:
    """Plot multiple return series with optional raw background and full-length means."""
    y_series: list[np.ndarray] = []
    plt.figure(figsize=(10, 4))
    for idx, (label, values) in enumerate(curves.items()):
        values_arr = np.asarray(values, dtype=float)
        if values_arr.size == 0:
            continue
        resolved_window = _resolve_window(window, context, values_arr.size)
        smooth = _rolling_mean_full_length(values_arr, resolved_window)
        x = np.arange(values_arr.size)
        color = _pick_color(label, idx)
        if show_raw_background:
            y_series.append(values_arr)
        y_series.append(smooth)
        if show_raw_background:
            plt.plot(x, values_arr, linewidth=1.0, color=color, alpha=raw_alpha)
        plt.plot(x, smooth, linewidth=2.2, label=f"{label} return (window={resolved_window})", color=color)

    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Return")
    resolved_ylim = return_ylim or (_focused_ylim(y_series, padding_ratio=0.08) if focus_ylim else None)
    if resolved_ylim is not None:
        plt.ylim(*resolved_ylim)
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
        context="learning",
    )


