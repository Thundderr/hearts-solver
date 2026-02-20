from dataclasses import dataclass, field
import torch


@dataclass
class TrainingConfig:
    # DQN hyperparameters
    dqn_games: int = 100_000
    replay_buffer_size: int = 100_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_games: int = 50_000
    target_update_freq: int = 1000
    dqn_batch_size: int = 256
    dqn_lr: float = 1e-4

    # PPO hyperparameters
    ppo_games: int = 500_000
    games_per_batch: int = 256
    ppo_epochs: int = 4
    minibatch_size: int = 512
    clip_ratio: float = 0.2
    ppo_lr: float = 3e-4
    gae_lambda: float = 0.95
    gamma: float = 0.99
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    # Self-play
    policy_pool_size: int = 20
    pool_opponent_prob: float = 0.3
    snapshot_interval: int = 10_000
    eval_interval: int = 5_000
    eval_games: int = 1000

    # Network
    hidden_size: int = 256

    # General
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    seed: int = 42
