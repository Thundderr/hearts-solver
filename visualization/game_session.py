"""Manages a human-vs-AI game session."""
import random

from hearts.game import HeartsGame
from hearts.card import Card, Suit, Rank, card_to_index, index_to_card
from agents.base import Agent
from agents.rule_based_agent import RuleBasedAgent


class GameSession:
    """Wraps HeartsGame for human-vs-AI play via the web UI.

    Human is always player 0 (South). AI plays as players 1 (West), 2 (North), 3 (East).
    """

    POSITION_NAMES = ['South (You)', 'West (AI)', 'North (AI)', 'East (AI)']

    def __init__(self, ai_agents: list[Agent] = None):
        self.game = HeartsGame()
        self.ai_agents = ai_agents or [RuleBasedAgent() for _ in range(3)]
        self.last_trick_result = None
        self.hand_results = None

    def new_game(self):
        """Start a brand new game."""
        self.game = HeartsGame()
        self.hand_results = None
        self._start_hand()

    def _start_hand(self):
        """Deal and set up a new hand."""
        self.game.deal()
        self.last_trick_result = None
        self.hand_results = None

        # If HOLD (no passing), AI can play immediately if they lead
        if self.game.phase == 'playing':
            self._ai_play_until_human_turn()

    # Sort order for display: clubs, diamonds, spades, hearts
    _DISPLAY_SUIT_ORDER = {Suit.CLUBS: 0, Suit.DIAMONDS: 1, Suit.SPADES: 2, Suit.HEARTS: 3}

    def _display_sort_key(self, card: Card):
        return (self._DISPLAY_SUIT_ORDER[card.suit], card.rank)

    def get_state(self) -> dict:
        """Get the full visible state for the frontend."""
        human = 0
        game = self.game

        state = {
            'phase': game.phase,
            'hand': [self._card_to_dict(c) for c in sorted(game.hands[human], key=self._display_sort_key)],
            'hand_sizes': [len(game.hands[i]) for i in range(4)],
            'current_trick': [
                {'card': self._card_to_dict(c), 'player': p, 'position': self.POSITION_NAMES[p]}
                for c, p in zip(game.current_trick.cards, game.current_trick.players)
            ],
            'current_player': game.get_current_player() if game.phase == 'playing' else None,
            'is_human_turn': game.phase == 'playing' and game.get_current_player() == human,
            'legal_actions': [self._card_to_dict(c) for c in game.get_legal_actions(human)],
            'legal_action_ids': [c.index for c in game.get_legal_actions(human)],
            'hearts_broken': game.hearts_broken,
            'tricks_played': game.tricks_played,
            'hand_scores': game.hand_scores,
            'cumulative_scores': game.cumulative_scores,
            'pass_direction': game.pass_direction.name if game.phase == 'passing' else None,
            'positions': self.POSITION_NAMES,
            'last_trick': self.last_trick_result,
            'hand_results': self.hand_results,
            'game_over': game.is_game_over(),
            'winner': game.get_winner(),
        }
        return state

    def pass_cards(self, card_indices: list[int]) -> dict:
        """Human passes 3 cards. AI agents also pass. Returns new state."""
        if self.game.phase != 'passing':
            return {'error': 'Not in passing phase'}

        # Human pass
        cards = [index_to_card(idx) for idx in card_indices]
        try:
            self.game.set_pass(0, cards)
        except ValueError as e:
            return {'error': str(e)}

        # AI passes (if not already triggered by set_pass completing all 4)
        if self.game.phase == 'passing':
            for i in range(1, 4):
                if self.game.pending_passes[i] is None:
                    state = self.game.get_state(i)
                    ai_pass = self.ai_agents[i - 1].choose_pass(
                        list(self.game.hands[i]),
                        self.game.pass_direction,
                        state
                    )
                    self.game.set_pass(i, ai_pass)

        # After passing, AI might need to play first
        if self.game.phase == 'playing':
            self._ai_play_until_human_turn()

        return self.get_state()

    def play_card(self, card_index: int) -> dict:
        """Human plays a card. AI responds. Returns new state."""
        if self.game.phase != 'playing':
            return {'error': 'Not in playing phase'}

        if self.game.get_current_player() != 0:
            return {'error': 'Not your turn'}

        card = index_to_card(card_index)
        try:
            self.game.play_card(0, card)
        except ValueError as e:
            return {'error': str(e)}

        # If trick completed by human's play, record it
        if self.game.current_trick.is_empty and self.game.tricks_played > 0:
            self._record_last_trick()

        # Check if hand is over
        if self.game.is_hand_over():
            self._record_hand_results()
            return self.get_state()

        # Let AI play their turns
        self._ai_play_until_human_turn()

        return self.get_state()

    def next_hand(self) -> dict:
        """Start the next hand after a hand is over."""
        if not self.game.is_hand_over():
            return {'error': 'Hand is not over'}
        if self.game.is_game_over():
            return {'error': 'Game is over'}
        self._start_hand()
        return self.get_state()

    def _ai_play_until_human_turn(self):
        """Let AI agents play until it's the human's turn or hand ends."""
        while self.game.phase == 'playing' and self.game.get_current_player() != 0:
            player = self.game.get_current_player()
            state = self.game.get_state(player)
            legal = self.game.get_legal_actions(player)
            card = self.ai_agents[player - 1].choose_card(
                list(self.game.hands[player]), legal, state
            )
            self.game.play_card(player, card)

            # Check for trick completion
            if self.game.current_trick.is_empty and self.game.tricks_played > 0:
                self._record_last_trick()

            if self.game.is_hand_over():
                self._record_hand_results()
                return

    def _record_last_trick(self):
        """Record the result of the most recently completed trick."""
        if self.game.tricks_played == 0:
            return
        # The last completed trick is the one that the current_leader won
        winner = self.game.current_leader
        last_trick = self.game.tricks_taken[winner][-1] if self.game.tricks_taken[winner] else None
        if last_trick:
            self.last_trick_result = {
                'cards': [{'card': self._card_to_dict(c), 'player': p,
                           'position': self.POSITION_NAMES[p]}
                          for c, p in zip(last_trick.cards, last_trick.players)],
                'winner': winner,
                'winner_name': self.POSITION_NAMES[winner],
                'points': last_trick.points,
            }

    def _record_hand_results(self):
        """Record end-of-hand results."""
        self.hand_results = {
            'hand_scores': list(self.game.hand_scores),
            'cumulative_scores': list(self.game.cumulative_scores),
            'positions': self.POSITION_NAMES,
            'game_over': self.game.is_game_over(),
            'winner': self.game.get_winner(),
        }

    @staticmethod
    def _card_to_dict(card: Card) -> dict:
        suit_names = {Suit.CLUBS: 'clubs', Suit.DIAMONDS: 'diamonds',
                      Suit.HEARTS: 'hearts', Suit.SPADES: 'spades'}
        suit_symbols = {Suit.CLUBS: '\u2663', Suit.DIAMONDS: '\u2666',
                        Suit.HEARTS: '\u2665', Suit.SPADES: '\u2660'}
        return {
            'index': card.index,
            'rank': card.rank.symbol,
            'suit': suit_names[card.suit],
            'suit_symbol': suit_symbols[card.suit],
            'display': f'{card.rank.symbol}{suit_symbols[card.suit]}',
            'is_penalty': card.is_penalty,
            'penalty_points': card.penalty_points,
        }
