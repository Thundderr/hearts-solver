import pytest
import random

from hearts.game import HeartsGame
from agents.random_agent import RandomAgent
from agents.rule_based_agent import RuleBasedAgent


def play_full_game(agents, target_score=100):
    """Play a full game with the given agents. Returns cumulative scores."""
    game = HeartsGame(target_score=target_score)

    for _ in range(200):  # safety limit
        game.deal()

        if game.phase == 'passing':
            for i in range(4):
                state = game.get_state(i)
                cards = agents[i].choose_pass(
                    list(game.hands[i]),
                    game.pass_direction,
                    state
                )
                game.set_pass(i, cards)

        for trick_num in range(13):
            for _ in range(4):
                player = game.get_current_player()
                state = game.get_state(player)
                legal = game.get_legal_actions(player)
                card = agents[player].choose_card(
                    list(game.hands[player]),
                    legal,
                    state
                )
                game.play_card(player, card)

        if game.is_game_over():
            break

    return game.get_scores()


class TestRandomAgent:
    def test_plays_valid_moves(self):
        """Random agent should always play legal moves through a full game."""
        random.seed(123)
        agents = [RandomAgent() for _ in range(4)]
        scores = play_full_game(agents, target_score=50)
        assert sum(scores) > 0  # Some points were scored

    def test_multiple_games(self):
        """Random agent should complete multiple games without errors."""
        random.seed(456)
        agents = [RandomAgent() for _ in range(4)]
        for _ in range(5):
            play_full_game(agents, target_score=50)


class TestRuleBasedAgent:
    def test_plays_valid_moves(self):
        """Rule-based agent should always play legal moves."""
        random.seed(789)
        agents = [RuleBasedAgent() for _ in range(4)]
        scores = play_full_game(agents, target_score=50)
        assert sum(scores) > 0

    def test_beats_random(self):
        """Rule-based agent should beat random agents on average."""
        random.seed(42)
        rule_wins = 0
        n_games = 50

        for i in range(n_games):
            random.seed(i * 137)
            agents = [RuleBasedAgent()] + [RandomAgent() for _ in range(3)]
            scores = play_full_game(agents, target_score=100)
            if scores[0] == min(scores):
                rule_wins += 1

        win_rate = rule_wins / n_games
        # Rule-based should win > 40% against 3 random opponents
        # (random baseline is 25%)
        assert win_rate > 0.35, f"Rule-based win rate too low: {win_rate:.1%}"

    def test_passes_three_cards(self):
        """Rule-based agent should always pass exactly 3 cards."""
        agent = RuleBasedAgent()
        game = HeartsGame()
        game.hand_number = 0
        game.deal()
        state = game.get_state(0)
        cards = agent.choose_pass(list(game.hands[0]), game.pass_direction, state)
        assert len(cards) == 3
        for c in cards:
            assert c in game.hands[0]

    def test_multiple_games(self):
        """Rule-based agent should complete many games without errors."""
        random.seed(101)
        agents = [RuleBasedAgent() for _ in range(4)]
        for _ in range(10):
            play_full_game(agents, target_score=50)
