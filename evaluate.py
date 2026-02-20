"""CLI entry point for evaluating Hearts AI agents."""
import argparse
import random

import numpy as np
import torch

from hearts.game import HeartsGame
from models.networks import HeartsNet
from agents.ppo_agent import PPOAgent
from agents.dqn_agent import DQNAgent
from agents.random_agent import RandomAgent
from agents.rule_based_agent import RuleBasedAgent
from training.self_play import evaluate_against_baseline


def evaluate_detailed(model_path: str, opponent_type: str, n_games: int,
                      device: str = 'cpu'):
    """Run detailed evaluation of a trained model."""
    checkpoint = torch.load(model_path, weights_only=False, map_location=device)
    network = HeartsNet().to(device)
    network.load_state_dict(checkpoint['network'])
    network.eval()

    agent = PPOAgent(network, device=device, deterministic=True)

    if opponent_type == 'random':
        opponents = [RandomAgent() for _ in range(3)]
    else:
        opponents = [RuleBasedAgent() for _ in range(3)]

    agents = [agent] + opponents

    scores_ai = []
    scores_opp = [[], [], []]
    wins = 0
    moon_shots = 0
    moon_attempts_detected = 0

    for game_num in range(n_games):
        game = HeartsGame(target_score=200)
        game.deal()

        if game.phase == 'passing':
            for i in range(4):
                state = game.get_state(i)
                cards = agents[i].choose_pass(
                    list(game.hands[i]), game.pass_direction, state
                )
                game.set_pass(i, cards)

        for _ in range(13):
            for _ in range(4):
                player = game.get_current_player()
                state = game.get_state(player)
                legal = game.get_legal_actions(player)
                card = agents[player].choose_card(
                    list(game.hands[player]), legal, state
                )
                game.play_card(player, card)

        hand_scores = game.get_hand_scores()
        scores_ai.append(hand_scores[0])
        for i in range(3):
            scores_opp[i].append(hand_scores[i + 1])

        if hand_scores[0] == min(hand_scores):
            wins += 1

        # Detect moon shots
        if any(s == 0 for s in hand_scores) and any(s == 26 for s in hand_scores):
            if hand_scores[0] == 0:
                moon_shots += 1

    scores_ai = np.array(scores_ai)
    all_opp = np.concatenate([np.array(s) for s in scores_opp])

    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS ({n_games} games vs {opponent_type})")
    print(f"{'='*60}")
    print(f"AI Average Score:       {scores_ai.mean():.2f} (std: {scores_ai.std():.2f})")
    print(f"Opponent Average Score: {all_opp.mean():.2f} (std: {all_opp.std():.2f})")
    print(f"AI Win Rate:            {wins/n_games:.1%}")
    print(f"AI Moon Shots:          {moon_shots}")
    print(f"\nScore Distribution:")
    print(f"  0 points:  {(scores_ai == 0).sum()} ({(scores_ai == 0).mean():.1%})")
    print(f"  1-5 pts:   {((scores_ai >= 1) & (scores_ai <= 5)).sum()}")
    print(f"  6-10 pts:  {((scores_ai >= 6) & (scores_ai <= 10)).sum()}")
    print(f"  11-15 pts: {((scores_ai >= 11) & (scores_ai <= 15)).sum()}")
    print(f"  16-20 pts: {((scores_ai >= 16) & (scores_ai <= 20)).sum()}")
    print(f"  21-26 pts: {((scores_ai >= 21) & (scores_ai <= 26)).sum()}")
    print(f"  26 pts:    {(scores_ai == 26).sum()} (got mooned)")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Hearts AI')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--opponents', choices=['random', 'rule_based'],
                       default='rule_based', help='Opponent type')
    parser.add_argument('--games', type=int, default=10000,
                       help='Number of games to evaluate')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    evaluate_detailed(args.model, args.opponents, args.games, args.device)


if __name__ == '__main__':
    main()
