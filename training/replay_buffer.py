import random
from collections import deque

import numpy as np


class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool, action_mask: np.ndarray,
             next_action_mask: np.ndarray):
        self.buffer.append((state, action, reward, next_state, done, action_mask, next_action_mask))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, masks, next_masks = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
            np.array(masks),
            np.array(next_masks),
        )

    def __len__(self):
        return len(self.buffer)


class RolloutBuffer:
    """Buffer for collecting PPO rollouts (on-policy data)."""

    def __init__(self):
        self.states = []
        self.actions = []
        self.action_masks = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def push(self, state: np.ndarray, action: int, action_mask: np.ndarray,
             log_prob: float, reward: float, value: float, done: bool):
        self.states.append(state)
        self.actions.append(action)
        self.action_masks.append(action_mask)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.action_masks.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def get_batches(self, gamma: float, gae_lambda: float, batch_size: int):
        """Compute advantages and yield minibatches."""
        n = len(self.states)
        if n == 0:
            return

        states = np.array(self.states)
        actions = np.array(self.actions)
        action_masks = np.array(self.action_masks)
        old_log_probs = np.array(self.log_probs, dtype=np.float32)
        rewards = np.array(self.rewards, dtype=np.float32)
        values = np.array(self.values, dtype=np.float32)
        dones = np.array(self.dones, dtype=np.float32)

        # Compute GAE advantages
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            if t == n - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + values

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        # Yield random minibatches
        indices = np.arange(n)
        np.random.shuffle(indices)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]
            yield (
                states[idx],
                actions[idx],
                action_masks[idx],
                old_log_probs[idx],
                returns[idx],
                advantages[idx],
            )

    def __len__(self):
        return len(self.states)
