from abc import ABC, abstractmethod

from hearts.card import Card
from hearts.passing import PassDirection


class Agent(ABC):
    """Abstract base class for Hearts-playing agents."""

    @abstractmethod
    def choose_pass(self, hand: list[Card], direction: PassDirection, game_state: dict) -> list[Card]:
        """Select 3 cards to pass."""
        ...

    @abstractmethod
    def choose_card(self, hand: list[Card], legal_actions: list[Card], game_state: dict) -> Card:
        """Select a card to play from the legal actions."""
        ...

    def on_trick_complete(self, trick_cards: list[Card], trick_players: list[int], winner: int):
        """Called after each trick completes. Override for tracking/learning."""
        pass

    def on_hand_complete(self, hand_scores: list[int], cumulative_scores: list[int]):
        """Called after each hand completes. Override for tracking/learning."""
        pass
