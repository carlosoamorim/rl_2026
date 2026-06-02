from __future__ import annotations

from copy import deepcopy
import json
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from stable_baselines3.common.monitor import Monitor

from .sb3_helpers import EpisodeReturnCallback, evaluate_sb3_policy


def _jsonable(value: Any) -> Any:
    """Convert NumPy scalars and arrays into plain Python objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _normalize_candidate(
    candidate: Mapping[str, Any],
    index: int,
) -> tuple[str, dict[str, Any]]:
    name = str(candidate.get("name", f"candidate_{index:02d}"))
    overrides = {key: value for key, value in candidate.items() if key != "name"}
    return name, overrides


def _merge_params(
    base_params: Mapping[str, Any],
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    merged = deepcopy(dict(base_params))
    merged.update(dict(overrides))
    return merged


def _sample_from_spec(spec: Mapping[str, Any], rng: np.random.Generator) -> Any:
    spec_type = str(spec.get("type", "categorical")).lower().strip()

    if spec_type == "categorical":
        values = list(spec["values"])
        if not values:
            raise ValueError("categorical search space requires at least one value")
        return values[int(rng.integers(0, len(values)))]

    if spec_type == "int":
        low = int(spec["low"])
        high = int(spec["high"])
        step = int(spec.get("step", 1))
        if step <= 0:
            raise ValueError("int search space step must be positive")
        values = list(range(low, high + 1, step))
        if not values:
            raise ValueError("int search space produced no values")
        return values[int(rng.integers(0, len(values)))]

    if spec_type == "uniform":
        low = float(spec["low"])
        high = float(spec["high"])
        sampled = float(rng.uniform(low, high))
        decimals = spec.get("decimals")
        return round(sampled, int(decimals)) if decimals is not None else sampled

    if spec_type == "loguniform":
        low = float(spec["low"])
        high = float(spec["high"])
        if low <= 0.0 or high <= 0.0:
            raise ValueError("loguniform bounds must be positive")
        sampled = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        decimals = spec.get("decimals")
        return round(sampled, int(decimals)) if decimals is not None else sampled

    raise ValueError(f"Unsupported search space type: {spec_type}")


def _suggest_from_optuna_trial(trial, name: str, spec: Mapping[str, Any]) -> Any:
    spec_type = str(spec.get("type", "categorical")).lower().strip()

    if spec_type == "categorical":
        values = list(spec["values"])
        if not values:
            raise ValueError("categorical search space requires at least one value")
        return trial.suggest_categorical(name, values)

    if spec_type == "int":
        low = int(spec["low"])
        high = int(spec["high"])
        step = int(spec.get("step", 1))
        log = bool(spec.get("log", False))
        return trial.suggest_int(name, low, high, step=step, log=log)

    if spec_type == "uniform":
        low = float(spec["low"])
        high = float(spec["high"])
        sampled = float(trial.suggest_float(name, low, high))
        decimals = spec.get("decimals")
        return round(sampled, int(decimals)) if decimals is not None else sampled

    if spec_type == "loguniform":
        low = float(spec["low"])
        high = float(spec["high"])
        sampled = float(trial.suggest_float(name, low, high, log=True))
        decimals = spec.get("decimals")
        return round(sampled, int(decimals)) if decimals is not None else sampled

    raise ValueError(f"Unsupported search space type: {spec_type}")


def sample_random_search_candidates(
    *,
    search_space: Mapping[str, Mapping[str, Any]],
    n_trials: int,
    seed: int = 42,
    include_baseline: bool = True,
) -> list[dict[str, Any]]:
    """Sample a small set of unique parameter configurations for random search."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")

    rng = np.random.default_rng(seed)
    sampled_candidates: list[dict[str, Any]] = []
    seen_signatures: set[str] = set()

    if include_baseline:
        sampled_candidates.append({"name": "baseline"})

    max_attempts = max(20, n_trials * 20)
    attempts = 0

    while len(sampled_candidates) < n_trials + int(include_baseline) and attempts < max_attempts:
        attempts += 1
        overrides = {
            key: _sample_from_spec(spec, rng)
            for key, spec in search_space.items()
        }
        signature = json.dumps(
            {key: _jsonable(value) for key, value in sorted(overrides.items())},
            sort_keys=True,
        )
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        sampled_candidates.append(
            {
                "name": f"random_{len(sampled_candidates):02d}",
                **overrides,
            }
        )

    expected_total = n_trials + int(include_baseline)
    if len(sampled_candidates) < expected_total:
        raise RuntimeError(
            "Could not sample enough unique random-search candidates from the provided space"
        )

    return sampled_candidates


def train_and_evaluate_sb3(
    *,
    model_cls,
    algorithm_name: str,
    env_factory: Callable[[], object],
    params: Mapping[str, Any],
    total_timesteps: int | None = None,
    eval_episodes: int = 1000,
    seed: int = 42,
    device: str = "auto",
    progress_every: int = 0,
    policy: str = "MlpPolicy",
) -> dict[str, Any]:
    """Train one SB3 agent and return JSON-serializable metrics and curves."""
    resolved_params = deepcopy(dict(params))
    resolved_total_timesteps = int(
        resolved_params.pop("total_timesteps", total_timesteps)
        if total_timesteps is None
        else total_timesteps
    )
    resolved_params.pop("total_timesteps", None)
    if resolved_total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")

    np.random.seed(seed)
    callback = EpisodeReturnCallback(progress_every=progress_every)
    train_env = Monitor(env_factory())

    try:
        model = model_cls(
            policy=policy,
            env=train_env,
            verbose=0,
            seed=seed,
            device=device,
            **resolved_params,
        )
        model.learn(total_timesteps=resolved_total_timesteps, callback=callback)

        np.random.seed(seed)
        mean_return, survival_rate, eval_returns, eval_survival_flags = evaluate_sb3_policy(
            model,
            env_factory,
            n_episodes=eval_episodes,
            seed=seed,
        )
    finally:
        train_env.close()

    return {
        "algorithm": algorithm_name.lower(),
        "seed": int(seed),
        "train_config": {
            **{key: _jsonable(value) for key, value in resolved_params.items()},
            "total_timesteps": int(resolved_total_timesteps),
        },
        "metrics": {
            "mean_return": float(mean_return),
            "survival_rate_pct": float(survival_rate),
            "episodes_recorded": int(len(callback.episode_returns)),
        },
        "curves": {
            "train_returns": [float(value) for value in callback.episode_returns],
            "eval_returns": eval_returns.tolist(),
            "eval_survival_flags": eval_survival_flags.tolist(),
        },
    }


def run_sb3_hyperparameter_search(
    *,
    model_cls,
    algorithm_name: str,
    env_factory: Callable[[], object],
    base_params: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    search_total_timesteps: int,
    eval_episodes: int,
    seed: int = 42,
    device: str = "auto",
    progress_every: int = 0,
    policy: str = "MlpPolicy",
) -> dict[str, Any]:
    """Run a candidate search around an existing SB3 configuration."""
    results: list[dict[str, Any]] = []
    n_candidates = len(candidates)

    for index, candidate in enumerate(candidates, start=1):
        candidate_name, overrides = _normalize_candidate(candidate, index)
        merged_params = _merge_params(base_params, overrides)

        print(f"[{algorithm_name.upper()}] Candidate {index}/{n_candidates}: {candidate_name}")
        print(f"Overrides: {overrides if overrides else 'baseline config'}")

        candidate_result = train_and_evaluate_sb3(
            model_cls=model_cls,
            algorithm_name=algorithm_name,
            env_factory=env_factory,
            params=merged_params,
            total_timesteps=search_total_timesteps,
            eval_episodes=eval_episodes,
            seed=seed,
            device=device,
            progress_every=progress_every,
            policy=policy,
        )
        candidate_result["candidate_name"] = candidate_name
        candidate_result["candidate_overrides"] = {
            key: _jsonable(value) for key, value in overrides.items()
        }
        results.append(candidate_result)

        print(
            f"Result: mean_return={candidate_result['metrics']['mean_return']:.4f} | "
            f"survival={candidate_result['metrics']['survival_rate_pct']:.2f}%"
        )

    ranked = sorted(
        results,
        key=lambda item: (
            float(item["metrics"]["mean_return"]),
            float(item["metrics"]["survival_rate_pct"]),
        ),
        reverse=True,
    )

    for rank, item in enumerate(ranked, start=1):
        item["rank"] = int(rank)

    return {
        "algorithm": algorithm_name.lower(),
        "seed": int(seed),
        "search_type": "candidate_list",
        "search_total_timesteps": int(search_total_timesteps),
        "eval_episodes": int(eval_episodes),
        "candidates": ranked,
        "best_candidate": deepcopy(ranked[0]) if ranked else None,
    }


def run_sb3_random_search(
    *,
    model_cls,
    algorithm_name: str,
    env_factory: Callable[[], object],
    base_params: Mapping[str, Any],
    search_space: Mapping[str, Mapping[str, Any]],
    n_trials: int,
    search_total_timesteps: int,
    eval_episodes: int,
    seed: int = 42,
    device: str = "auto",
    progress_every: int = 0,
    policy: str = "MlpPolicy",
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Sample candidate configurations from a search space and evaluate them."""
    candidates = sample_random_search_candidates(
        search_space=search_space,
        n_trials=n_trials,
        seed=seed,
        include_baseline=include_baseline,
    )
    result = run_sb3_hyperparameter_search(
        model_cls=model_cls,
        algorithm_name=algorithm_name,
        env_factory=env_factory,
        base_params=base_params,
        candidates=candidates,
        search_total_timesteps=search_total_timesteps,
        eval_episodes=eval_episodes,
        seed=seed,
        device=device,
        progress_every=progress_every,
        policy=policy,
    )
    result["search_type"] = "random"
    result["n_random_trials"] = int(n_trials)
    result["include_baseline"] = bool(include_baseline)
    result["search_space"] = {
        key: {inner_key: _jsonable(inner_value) for inner_key, inner_value in spec.items()}
        for key, spec in search_space.items()
    }
    return result


def run_sb3_optuna_search(
    *,
    model_cls,
    algorithm_name: str,
    env_factory: Callable[[], object],
    base_params: Mapping[str, Any],
    search_space: Mapping[str, Mapping[str, Any]],
    n_trials: int,
    search_total_timesteps: int,
    eval_episodes: int,
    seed: int = 42,
    device: str = "auto",
    progress_every: int = 0,
    policy: str = "MlpPolicy",
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run a lightweight Optuna search over an SB3 configuration space."""
    try:
        import optuna
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Optuna is required for run_sb3_optuna_search. Install it with `pip install optuna`."
        ) from exc

    if n_trials <= 0:
        raise ValueError("n_trials must be positive")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    results: list[dict[str, Any]] = []

    if include_baseline:
        print(f"[{algorithm_name.upper()}] Baseline evaluation before Optuna search")
        baseline_result = train_and_evaluate_sb3(
            model_cls=model_cls,
            algorithm_name=algorithm_name,
            env_factory=env_factory,
            params=base_params,
            total_timesteps=search_total_timesteps,
            eval_episodes=eval_episodes,
            seed=seed,
            device=device,
            progress_every=progress_every,
            policy=policy,
        )
        baseline_result["candidate_name"] = "baseline"
        baseline_result["candidate_overrides"] = {}
        results.append(baseline_result)
        print(
            f"Baseline result: mean_return={baseline_result['metrics']['mean_return']:.4f} | "
            f"survival={baseline_result['metrics']['survival_rate_pct']:.2f}%"
        )

    def objective(trial) -> float:
        overrides = {
            key: _suggest_from_optuna_trial(trial, key, spec)
            for key, spec in search_space.items()
        }
        merged_params = _merge_params(base_params, overrides)
        candidate_name = f"trial_{trial.number:02d}"

        print(f"[{algorithm_name.upper()}] Optuna trial {trial.number + 1}/{n_trials}: {candidate_name}")
        print(f"Overrides: {overrides}")

        candidate_result = train_and_evaluate_sb3(
            model_cls=model_cls,
            algorithm_name=algorithm_name,
            env_factory=env_factory,
            params=merged_params,
            total_timesteps=search_total_timesteps,
            eval_episodes=eval_episodes,
            seed=seed,
            device=device,
            progress_every=progress_every,
            policy=policy,
        )
        candidate_result["candidate_name"] = candidate_name
        candidate_result["candidate_overrides"] = {
            key: _jsonable(value) for key, value in overrides.items()
        }
        candidate_result["trial_number"] = int(trial.number)
        results.append(candidate_result)

        mean_return = float(candidate_result["metrics"]["mean_return"])
        survival_rate = float(candidate_result["metrics"]["survival_rate_pct"])
        trial.set_user_attr("candidate_name", candidate_name)
        trial.set_user_attr("survival_rate_pct", survival_rate)
        trial.set_user_attr("train_config", candidate_result["train_config"])

        print(f"Result: mean_return={mean_return:.4f} | survival={survival_rate:.2f}%")
        return mean_return

    study.optimize(objective, n_trials=n_trials)

    ranked = sorted(
        results,
        key=lambda item: (
            float(item["metrics"]["mean_return"]),
            float(item["metrics"]["survival_rate_pct"]),
        ),
        reverse=True,
    )

    for rank, item in enumerate(ranked, start=1):
        item["rank"] = int(rank)

    best_candidate = deepcopy(ranked[0]) if ranked else None
    best_trial = None
    if study.best_trial is not None:
        best_trial = {
            "number": int(study.best_trial.number),
            "value": float(study.best_trial.value),
            "params": {key: _jsonable(value) for key, value in study.best_trial.params.items()},
            "user_attrs": {
                key: _jsonable(value) for key, value in study.best_trial.user_attrs.items()
            },
        }

    return {
        "algorithm": algorithm_name.lower(),
        "seed": int(seed),
        "search_type": "optuna",
        "search_total_timesteps": int(search_total_timesteps),
        "eval_episodes": int(eval_episodes),
        "n_trials": int(n_trials),
        "include_baseline": bool(include_baseline),
        "search_space": {
            key: {inner_key: _jsonable(inner_value) for inner_key, inner_value in spec.items()}
            for key, spec in search_space.items()
        },
        "candidates": ranked,
        "best_candidate": best_candidate,
        "best_trial": best_trial,
    }
