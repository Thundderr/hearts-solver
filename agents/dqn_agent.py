import random

import numpy as np
import torch

from agents.base import Agent
from hearts.card import Card, card_to_index, index_to_card
from hearts.passing import PassDirection
from models.encoding import encode_state, get_action_mask
from models.networks import HeartsNet


class DQNAgent(Agent):
    """Deep Q-Network agent for Hearts."""

    def __init__(self, network: HeartsNet, device: str = 'cpu', epsilon: float = 0.0):
        self.network = network
        self.device = device
        self.epsilon = epsilon

    def choose_pass(self, hand: list[Card], direction: PassDirection, game_state: dict) -> list[Card]:
        # DQN uses heuristic passing (same as rule-based for simplicity)
        # The ML focus is on card play decisions
        from agents.rule_based_agent import RuleBasedAgent
        return RuleBasedAgent().choose_pass(hand, direction, game_state)

    def choose_card(self, hand: list[Card], legal_actions: list[Card], game_state: dict) -> Card:
        if random.random() < self.epsilon:
            return random.choice(legal_actions)

        state = encode_state(game_state)
        mask = get_action_mask(legal_actions)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values, _ = self.network(state_t, mask_t)

        action_idx = q_values.argmax(dim=-1).item()
        return index_to_card(action_idx)

    def get_q_values(self, state: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Get Q-values for a state (used during training)."""
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            q_values, _ = self.network(state_t, mask_t)

        return q_values.cpu().numpy()[0]
