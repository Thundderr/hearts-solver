"""CLI entry point for training Hearts AI agents."""
import argparse
import random

import numpy as np
import torch

from training.config import TrainingConfig
from training.trainer import DQNTrainer, PPOTrainer


def main():
    parser = argparse.ArgumentParser(description='Train Hearts AI')
    parser.add_argument('--mode', choices=['dqn', 'ppo'], default='ppo',
                       help='Training mode: dqn or ppo (default: ppo)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--dqn-pretrain', type=str, default=None,
                       help='Path to DQN checkpoint to initialize PPO from')
    parser.add_argument('--games', type=int, default=None,
                       help='Number of games to train for')
    parser.add_argument('--eval-interval', type=int, default=None,
                       help='Evaluate every N games')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cpu/cuda)')
    args = parser.parse_args()

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = TrainingConfig(seed=args.seed)
    if args.device:
        config.device = args.device
    if args.eval_interval:
        config.eval_interval = args.eval_interval

    if args.mode == 'dqn':
        if args.games:
            config.dqn_games = args.games
        trainer = DQNTrainer(config)

        if args.resume:
            checkpoint = torch.load(args.resume, weights_only=False, map_location=config.device)
            trainer.network.load_state_dict(checkpoint['network'])
            trainer.optimizer.load_state_dict(checkpoint['optimizer'])
            trainer.games_played = checkpoint['games_played']
            trainer.target_network.load_state_dict(trainer.network.state_dict())
            print(f"Resumed DQN from game {trainer.games_played}")

        trainer.train()

    elif args.mode == 'ppo':
        if args.games:
            config.ppo_games = args.games
        trainer = PPOTrainer(config)

        if args.dqn_pretrain:
            trainer.load_from_dqn(args.dqn_pretrain)

        if args.resume:
            checkpoint = torch.load(args.resume, weights_only=False, map_location=config.device)
            trainer.network.load_state_dict(checkpoint['network'])
            trainer.optimizer.load_state_dict(checkpoint['optimizer'])
            trainer.games_played = checkpoint['games_played']
            print(f"Resumed PPO from game {trainer.games_played}")

        trainer.train()


if __name__ == '__main__':
    main()
