import os
import copy
from collections import deque

import torch

from models.networks import HeartsNet


class PolicyPool:
    """Maintains a pool of past policy snapshots for diverse self-play."""

    def __init__(self, max_size: int = 20):
        self.max_size = max_size
        self.policies: deque[dict] = deque(maxlen=max_size)
        self.steps: deque[int] = deque(maxlen=max_size)

    def save_snapshot(self, network: HeartsNet, step: int):
        """Save a copy of the current network weights."""
        snapshot = copy.deepcopy(network.state_dict())
        self.policies.append(snapshot)
        self.steps.append(step)

    def load_random(self, network: HeartsNet):
        """Load a random past policy into the network."""
        if not self.policies:
            return
        import random
        snapshot = random.choice(self.policies)
        network.load_state_dict(snapshot)

    def __len__(self):
        return len(self.policies)

    def save_to_disk(self, path: str):
        """Save the policy pool to disk."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'policies': list(self.policies),
            'steps': list(self.steps),
        }, path)

    def load_from_disk(self, path: str):
        """Load the policy pool from disk."""
        data = torch.load(path, weights_only=False)
        self.policies = deque(data['policies'], maxlen=self.max_size)
        self.steps = deque(data['steps'], maxlen=self.max_size)
