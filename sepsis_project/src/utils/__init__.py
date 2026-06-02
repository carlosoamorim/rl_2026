"""Utility helpers shared by notebooks and scripts."""

from .common import (
    evaluate_discrete_policy_detailed,
    moving_average,
    run_policy_iteration,
    run_clinical_random_baseline,
    run_random_baseline,
    set_global_seed,
    train_tabular_q_learning,
)
from .plotting import (
    plot_metric_bars,
    plot_return_and_survival_curve,
    plot_return_curves_comparison,
    plot_return_curve,
    plot_smoothed_return_curve,
    plot_state_visitation_and_reward_sparsity,
)
from .sb3_helpers import EpisodeReturnCallback, detect_torch_device, evaluate_sb3_policy
from .tuning import (
    run_sb3_hyperparameter_search,
    run_sb3_optuna_search,
    run_sb3_random_search,
    sample_random_search_candidates,
    train_and_evaluate_sb3,
)

__all__ = [
    "evaluate_discrete_policy_detailed",
    "moving_average",
    "run_policy_iteration",
    "run_clinical_random_baseline",
    "run_random_baseline",
    "set_global_seed",
    "train_tabular_q_learning",
    "plot_metric_bars",
    "plot_return_curves_comparison",
    "plot_return_curve",
    "plot_smoothed_return_curve",
    "plot_state_visitation_and_reward_sparsity",
    "plot_return_and_survival_curve",
    "EpisodeReturnCallback",
    "detect_torch_device",
    "evaluate_sb3_policy",
    "run_sb3_hyperparameter_search",
    "run_sb3_optuna_search",
    "run_sb3_random_search",
    "sample_random_search_candidates",
    "train_and_evaluate_sb3",
]
