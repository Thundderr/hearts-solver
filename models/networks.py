import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.encoding import PLAY_STATE_SIZE, CARD_DIM


class HeartsNet(nn.Module):
    """Neural network for Hearts AI.

    Shared trunk with separate policy and value heads.
    Used by both DQN (Q-values from policy head) and PPO (policy + value).
    """

    def __init__(self, state_size: int = PLAY_STATE_SIZE, action_size: int = CARD_DIM,
                 hidden_size: int = 256):
        super().__init__()

        self.trunk = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
        )

        # Policy head: outputs logits over 52 cards
        self.policy_head = nn.Linear(hidden_size // 2, action_size)

        # Value head: outputs scalar value estimate
        self.value_head = nn.Linear(hidden_size // 2, 1)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                nn.init.zeros_(module.bias)
        # Smaller init for output heads
        nn.init.xavier_normal_(self.policy_head.weight)
        nn.init.xavier_normal_(self.value_head.weight)

    def forward(self, state: torch.Tensor, action_mask: torch.Tensor | None = None):
        """Forward pass.

        Args:
            state: (batch, state_size) tensor
            action_mask: (batch, 52) binary mask of legal actions

        Returns:
            policy_logits: (batch, 52) masked logits
            value: (batch, 1) estimated value
        """
        features = self.trunk(state)
        logits = self.policy_head(features)
        value = self.value_head(features)

        if action_mask is not None:
            # Set illegal actions to -inf so softmax gives them 0 probability
            logits = logits.masked_fill(action_mask == 0, float('-inf'))

        return logits, value

    def get_action_probs(self, state: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Get action probabilities (softmax over masked logits)."""
        logits, _ = self.forward(state, action_mask)
        return F.softmax(logits, dim=-1)

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get just the value estimate."""
        features = self.trunk(state)
        return self.value_head(features)
