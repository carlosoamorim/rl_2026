from __future__ import annotations

from typing import Callable

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def detect_torch_device(preferred: str = "auto") -> tuple[str, str]:
    """Resolve compute device and return (device_name_for_sb3, human_readable_device)."""
    import torch

    preferred_norm = preferred.lower().strip()
    cuda_available = torch.cuda.is_available()

    if preferred_norm in {"cuda", "gpu"} and cuda_available:
        return "cuda", torch.cuda.get_device_name(0)

    if preferred_norm == "cpu":
        return "cpu", "CPU"

    if preferred_norm == "auto" and cuda_available:
        return "cuda", torch.cuda.get_device_name(0)

    return "cpu", "CPU"


class EpisodeReturnCallback(BaseCallback):
    """Record episode returns from Monitor infos during SB3 training."""

    def __init__(self, progress_every: int = 500):
        super().__init__()
        self.progress_every = progress_every
        self.episode_returns: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_returns.append(float(info["episode"]["r"]))
                n = len(self.episode_returns)
                if self.progress_every > 0 and n % self.progress_every == 0:
                    mean_last = float(np.mean(self.episode_returns[-100:]))
                    print(f"Episode {n} | Mean(100): {mean_last:.4f}")
        return True

def evaluate_sb3_policy(
    model,
    env_factory: Callable[[], object],
    n_episodes: int = 1000,
    seed: int = 42,
    max_steps: int = 1000,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate SB3 model with deterministic actions across episodes."""
    env = env_factory()
    returns: list[float] = []
    survivals: list[float] = []

    try:
        for i in range(n_episodes):
            obs, _ = env.reset(seed=seed + i)
            total = 0.0
            terminated, truncated = False, False
            last_info = {}
            steps = 0

            while not (terminated or truncated) and steps < max_steps:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = env.step(int(action))
                total += float(reward)
                steps += 1

            returns.append(total)

            # Prefer explicit info keys; fallback to terminal reward interpretation.
            info_survival = last_info.get("patient_survived", last_info.get("survived", None))
            if info_survival is None:
                survivals.append(1.0 if total > 0.0 else 0.0)
            else:
                survivals.append(float(info_survival))
    finally:
        env.close()

    returns_np = np.asarray(returns, dtype=float)
    survival_np = np.asarray(survivals, dtype=float)
    survival_rate_pct = float(np.mean(survival_np) * 100.0) if survivals else 0.0

    return float(np.mean(returns_np)) if returns else 0.0, survival_rate_pct, returns_np, survival_np
