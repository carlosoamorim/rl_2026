"""Centralized experiment configuration for all notebooks."""

SEED = 42
EVAL_EPISODES = 1000
PLOT_WINDOW = 50
SB3_PROGRESS_EVERY = 500
TABULAR_PROGRESS_EVERY = 500
PREFERRED_DEVICE = "auto"

Q_LEARNING_PARAMS = {
    "episodes": 30000,
    "alpha": 0.1,
    "gamma": 1.0,
    "epsilon": 0.2,
}

POLICY_ITERATION_PARAMS = {
    "gamma": 1.0,
    "theta": 1e-6,
}

DQN_PARAMS = {
    "learning_rate": 1e-3,
    "buffer_size": 50_000,
    "learning_starts": 1_000,
    "batch_size": 64,
    "gamma": 0.99,
    "train_freq": 4,
    "target_update_interval": 500,
    "total_timesteps": 100_000,
}

PPO_PARAMS = {
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "total_timesteps": 100_000,
}
