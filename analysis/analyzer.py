"""Analyze learned strategies of a trained Hearts AI."""
import random
from collections import defaultdict

import numpy as np
import torch

from hearts.game import HeartsGame
from hearts.card import Card, Suit, Rank, QUEEN_OF_SPADES, full_deck, card_to_index
from agents.ppo_agent import PPOAgent
from agents.rule_based_agent import RuleBasedAgent
from models.networks import HeartsNet
from models.encoding import encode_state, get_action_mask


class StrategyAnalyzer:
    """Analyze what a trained Hearts agent has learned."""

    def __init__(self, model_path: str, device: str = 'cpu'):
        checkpoint = torch.load(model_path, weights_only=False, map_location=device)
        self.network = HeartsNet().to(device)
        self.network.load_state_dict(checkpoint['network'])
        self.network.eval()
        self.device = device
        self.agent = PPOAgent(self.network, device=device, deterministic=True)

    def analyze_passing(self, n_hands: int = 10000) -> dict:
        """Analyze the bot's passing strategy."""
        pass_counts = defaultdict(int)  # card -> times passed
        pass_suit_counts = defaultdict(int)  # suit -> times passed
        queen_passed = 0
        high_spades_passed = 0
        void_attempts = defaultdict(int)  # suit -> times player tried to void
        total_passes = 0

        for _ in range(n_hands):
            game = HeartsGame()
            game.hand_number = random.randint(0, 2)  # skip HOLD
            game.deal()

            if game.phase != 'passing':
                continue

            state = game.get_state(0)
            hand = list(game.hands[0])
            passed = self.agent.choose_pass(hand, game.pass_direction, state)
            total_passes += 1

            for card in passed:
                pass_counts[repr(card)] += 1
                pass_suit_counts[card.suit.name] += 1

                if card == QUEEN_OF_SPADES:
                    queen_passed += 1
                if card.suit == Suit.SPADES and card.rank in (Rank.ACE, Rank.KING):
                    high_spades_passed += 1

            # Check for void attempts (passing all cards of a suit)
            for suit in Suit:
                suit_cards = [c for c in hand if c.suit == suit]
                suit_passed = [c for c in passed if c.suit == suit]
                if len(suit_cards) > 0 and len(suit_passed) == len(suit_cards) and len(suit_cards) <= 3:
                    void_attempts[suit.name] += 1

        return {
            'total_hands': total_passes,
            'queen_pass_rate': queen_passed / total_passes if total_passes > 0 else 0,
            'high_spades_pass_rate': high_spades_passed / total_passes if total_passes > 0 else 0,
            'suit_pass_distribution': {k: v / (total_passes * 3) for k, v in pass_suit_counts.items()},
            'void_attempt_rates': {k: v / total_passes for k, v in void_attempts.items()},
            'most_passed_cards': sorted(pass_counts.items(), key=lambda x: -x[1])[:10],
        }

    def analyze_leading(self, n_hands: int = 10000) -> dict:
        """Analyze what the bot leads with."""
        lead_suit_counts = defaultdict(int)
        lead_rank_counts = defaultdict(int)
        total_leads = 0
        spade_bleeds = 0  # leading spades to flush queen

        for _ in range(n_hands):
            game = HeartsGame()
            game.hand_number = 3  # HOLD to simplify
            game.deal()

            agents = [self.agent] + [RuleBasedAgent() for _ in range(3)]

            for trick in range(13):
                for _ in range(4):
                    player = game.get_current_player()
                    state = game.get_state(player)
                    legal = game.get_legal_actions(player)
                    card = agents[player].choose_card(list(game.hands[player]), legal, state)

                    # Track player 0's leads
                    if player == 0 and game.current_trick.is_empty and trick > 0:
                        total_leads += 1
                        lead_suit_counts[card.suit.name] += 1
                        lead_rank_counts[card.rank.symbol] += 1
                        if card.suit == Suit.SPADES:
                            spade_bleeds += 1

                    game.play_card(player, card)

                if game.is_hand_over():
                    break

        return {
            'total_leads': total_leads,
            'suit_distribution': {k: v / max(total_leads, 1) for k, v in lead_suit_counts.items()},
            'rank_distribution': {k: v / max(total_leads, 1) for k, v in lead_rank_counts.items()},
            'spade_bleed_rate': spade_bleeds / max(total_leads, 1),
        }

    def analyze_moon_shooting(self, n_hands: int = 50000) -> dict:
        """Analyze moon shooting behavior."""
        moon_attempts = 0
        moon_successes = 0
        total_hands = 0

        for _ in range(n_hands):
            game = HeartsGame()
            game.hand_number = random.randint(0, 3)
            game.deal()

            agents = [self.agent] + [RuleBasedAgent() for _ in range(3)]

            if game.phase == 'passing':
                for i in range(4):
                    state = game.get_state(i)
                    cards = agents[i].choose_pass(list(game.hands[i]), game.pass_direction, state)
                    game.set_pass(i, cards)

            for _ in range(13):
                for _ in range(4):
                    player = game.get_current_player()
                    state = game.get_state(player)
                    legal = game.get_legal_actions(player)
                    card = agents[player].choose_card(list(game.hands[player]), legal, state)
                    game.play_card(player, card)

            hand_scores = game.get_hand_scores()
            total_hands += 1

            # Player 0 shot the moon
            if hand_scores[0] == 0 and any(s == 26 for s in hand_scores[1:]):
                moon_successes += 1

            # Detect near-moon (took >= 20 points = likely attempt)
            raw_pre_moon = sum(c.penalty_points
                              for trick in game.tricks_taken[0]
                              for c in trick.cards)
            if raw_pre_moon >= 20:
                moon_attempts += 1

        return {
            'total_hands': total_hands,
            'moon_successes': moon_successes,
            'moon_success_rate': moon_successes / max(total_hands, 1),
            'moon_attempts': moon_attempts,
            'moon_attempt_rate': moon_attempts / max(total_hands, 1),
            'moon_conversion_rate': moon_successes / max(moon_attempts, 1),
        }

    def analyze_performance(self, n_hands: int = 10000) -> dict:
        """Overall performance metrics."""
        scores_ai = []
        scores_opp = []
        wins = 0

        for _ in range(n_hands):
            game = HeartsGame()
            game.hand_number = random.randint(0, 3)
            game.deal()

            agents = [self.agent] + [RuleBasedAgent() for _ in range(3)]

            if game.phase == 'passing':
                for i in range(4):
                    state = game.get_state(i)
                    cards = agents[i].choose_pass(list(game.hands[i]), game.pass_direction, state)
                    game.set_pass(i, cards)

            for _ in range(13):
                for _ in range(4):
                    player = game.get_current_player()
                    state = game.get_state(player)
                    legal = game.get_legal_actions(player)
                    card = agents[player].choose_card(list(game.hands[player]), legal, state)
                    game.play_card(player, card)

            hand_scores = game.get_hand_scores()
            scores_ai.append(hand_scores[0])
            opp_avg = sum(hand_scores[1:]) / 3
            scores_opp.append(opp_avg)

            if hand_scores[0] == min(hand_scores):
                wins += 1

        scores_ai = np.array(scores_ai)
        scores_opp = np.array(scores_opp)

        return {
            'total_hands': n_hands,
            'avg_score': float(scores_ai.mean()),
            'std_score': float(scores_ai.std()),
            'avg_opponent_score': float(scores_opp.mean()),
            'win_rate': wins / n_hands,
            'zero_point_hands': float((scores_ai == 0).mean()),
            'high_penalty_hands': float((scores_ai >= 20).mean()),
            'score_distribution': {
                '0': int((scores_ai == 0).sum()),
                '1-5': int(((scores_ai >= 1) & (scores_ai <= 5)).sum()),
                '6-10': int(((scores_ai >= 6) & (scores_ai <= 10)).sum()),
                '11-15': int(((scores_ai >= 11) & (scores_ai <= 15)).sum()),
                '16-20': int(((scores_ai >= 16) & (scores_ai <= 20)).sum()),
                '21-26': int(((scores_ai >= 21) & (scores_ai <= 26)).sum()),
            },
        }

    def full_report(self, n_hands: int = 10000):
        """Print a full strategy analysis report."""
        print("=" * 60)
        print("HEARTS AI STRATEGY ANALYSIS")
        print("=" * 60)

        print("\n--- Performance ---")
        perf = self.analyze_performance(n_hands)
        print(f"Avg Score: {perf['avg_score']:.2f} (+/- {perf['std_score']:.2f})")
        print(f"Opponent Avg: {perf['avg_opponent_score']:.2f}")
        print(f"Win Rate: {perf['win_rate']:.1%}")
        print(f"Zero-point hands: {perf['zero_point_hands']:.1%}")
        print(f"Score distribution: {perf['score_distribution']}")

        print("\n--- Passing Strategy ---")
        passing = self.analyze_passing(n_hands)
        print(f"Queen of Spades pass rate: {passing['queen_pass_rate']:.1%}")
        print(f"High spades (A/K) pass rate: {passing['high_spades_pass_rate']:.1%}")
        print(f"Suit distribution: {passing['suit_pass_distribution']}")
        print(f"Void attempt rates: {passing['void_attempt_rates']}")
        print(f"Most passed cards: {passing['most_passed_cards'][:5]}")

        print("\n--- Leading Strategy ---")
        leading = self.analyze_leading(n_hands)
        print(f"Suit preferences: {leading['suit_distribution']}")
        print(f"Spade bleed rate: {leading['spade_bleed_rate']:.1%}")

        print("\n--- Moon Shooting ---")
        moon = self.analyze_moon_shooting(min(n_hands, 50000))
        print(f"Moon success rate: {moon['moon_success_rate']:.2%}")
        print(f"Moon attempts: {moon['moon_attempt_rate']:.2%}")
        print(f"Conversion rate: {moon['moon_conversion_rate']:.1%}")

        print("=" * 60)
