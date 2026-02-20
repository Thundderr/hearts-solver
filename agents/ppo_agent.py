import numpy as np
import torch
import torch.nn.functional as F

from agents.base import Agent
from hearts.card import Card, card_to_index, index_to_card
from hearts.passing import PassDirection
from models.encoding import encode_state, get_action_mask
from models.networks import HeartsNet


class PPOAgent(Agent):
    """PPO (Proximal Policy Optimization) agent for Hearts."""

    def __init__(self, network: HeartsNet, device: str = 'cpu', deterministic: bool = False):
        self.network = network
        self.device = device
        self.deterministic = deterministic

    def choose_pass(self, hand: list[Card], direction: PassDirection, game_state: dict) -> list[Card]:
        # Use heuristic passing — the ML focus is on card play
        from agents.rule_based_agent import RuleBasedAgent
        return RuleBasedAgent().choose_pass(hand, direction, game_state)

    def choose_card(self, hand: list[Card], legal_actions: list[Card], game_state: dict) -> Card:
        state = encode_state(game_state)
        mask = get_action_mask(legal_actions)

        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, _ = self.network(state_t, mask_t)
            probs = F.softmax(logits, dim=-1)

        if self.deterministic:
            action_idx = probs.argmax(dim=-1).item()
        else:
            dist = torch.distributions.Categorical(probs)
            action_idx = dist.sample().item()

        return index_to_card(action_idx)

    def get_action_and_value(self, state: np.ndarray, mask: np.ndarray):
        """Get action, log_prob, and value for training.

        Returns:
            action: int (card index)
            log_prob: float
            value: float
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, value = self.network(state_t, mask_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), value.item()
