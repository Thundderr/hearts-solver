import random

from agents.base import Agent
from hearts.card import Card
from hearts.passing import PassDirection


class RandomAgent(Agent):
    """Agent that plays random legal cards."""

    def choose_pass(self, hand: list[Card], direction: PassDirection, game_state: dict) -> list[Card]:
        return random.sample(hand, 3)

    def choose_card(self, hand: list[Card], legal_actions: list[Card], game_state: dict) -> Card:
        return random.choice(legal_actions)
