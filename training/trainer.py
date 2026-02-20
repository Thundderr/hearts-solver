import os
import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from hearts.game import HeartsGame
from hearts.card import index_to_card, card_to_index
from models.networks import HeartsNet
from models.encoding import encode_state, get_action_mask
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from agents.rule_based_agent import RuleBasedAgent
from training.config import TrainingConfig
from training.replay_buffer import ReplayBuffer, RolloutBuffer
from training.policy_pool import PolicyPool
from training.self_play import play_game_collect_dqn, evaluate_against_baseline


class DQNTrainer:
    """Train a Hearts agent using Deep Q-Networks."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = config.device

        self.network = HeartsNet(hidden_size=config.hidden_size).to(self.device)
        self.target_network = HeartsNet(hidden_size=config.hidden_size).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())

        # CPU copy for fast inference during game generation (avoids CPU↔GPU transfer overhead)
        self.inference_net = HeartsNet(hidden_size=config.hidden_size).cpu()
        self.inference_net.load_state_dict(self.network.state_dict())

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.dqn_lr)
        self.buffer = ReplayBuffer(config.replay_buffer_size)
        self.games_played = 0

    def _sync_inference_net(self):
        """Copy GPU weights to CPU inference network."""
        self.inference_net.load_state_dict(
            {k: v.cpu() for k, v in self.network.state_dict().items()}
        )

    def get_epsilon(self) -> float:
        """Linearly decay epsilon from start to end."""
        progress = min(1.0, self.games_played / self.config.epsilon_decay_games)
        return self.config.epsilon_start + progress * (self.config.epsilon_end - self.config.epsilon_start)

    def train(self):
        """Main DQN training loop."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.log_dir, exist_ok=True)

        best_score = float('inf')
        log_losses = []

        pbar = tqdm(total=self.config.dqn_games, desc="DQN Training")

        while self.games_played < self.config.dqn_games:
            epsilon = self.get_epsilon()
            # Use CPU inference net for game generation (fast single-sample forward passes)
            agent = DQNAgent(self.inference_net, device='cpu', epsilon=epsilon)
            baselines = [RuleBasedAgent() for _ in range(3)]
            agents = [agent] + baselines

            game = HeartsGame(target_score=200)
            transitions = play_game_collect_dqn(game, agents)

            for t in transitions:
                self.buffer.push(*t)

            self.games_played += 1

            # Train on minibatch
            if len(self.buffer) >= self.config.dqn_batch_size:
                loss = self._train_step()
                log_losses.append(loss)

            # Update target network and inference net
            if self.games_played % self.config.target_update_freq == 0:
                self.target_network.load_state_dict(self.network.state_dict())
                self._sync_inference_net()

            # Evaluate
            if self.games_played % self.config.eval_interval == 0:
                metrics = evaluate_against_baseline(
                    self.network, self.device, n_games=self.config.eval_games
                )
                avg_loss = np.mean(log_losses[-1000:]) if log_losses else 0
                tqdm.write(
                    f"[Game {self.games_played}] "
                    f"eps={epsilon:.3f} loss={avg_loss:.4f} "
                    f"avg_score={metrics['avg_score']:.2f} "
                    f"win_rate={metrics['win_rate']:.1%} "
                    f"opp_avg={metrics['avg_opponent_score']:.2f}"
                )

                if metrics['avg_score'] < best_score:
                    best_score = metrics['avg_score']
                    self._save_checkpoint('best_dqn.pt')

            # Periodic checkpoint
            if self.games_played % self.config.snapshot_interval == 0:
                self._save_checkpoint(f'dqn_{self.games_played}.pt')

            pbar.update(1)

        pbar.close()
        self._save_checkpoint('final_dqn.pt')
        print(f"DQN training complete. Best avg score: {best_score:.2f}")

    def _train_step(self) -> float:
        states, actions, rewards, next_states, dones, masks, next_masks = \
            self.buffer.sample(self.config.dqn_batch_size)

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)
        masks_t = torch.FloatTensor(masks).to(self.device)
        next_masks_t = torch.FloatTensor(next_masks).to(self.device)

        # Current Q-values
        q_values, _ = self.network(states_t, masks_t)
        q_values = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-values
        with torch.no_grad():
            next_q, _ = self.target_network(next_states_t, next_masks_t)
            next_q_max = next_q.max(dim=1)[0]
            targets = rewards_t + self.config.gamma * next_q_max * (1 - dones_t)

        loss = F.mse_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        return loss.item()

    def _save_checkpoint(self, filename: str):
        path = os.path.join(self.config.checkpoint_dir, filename)
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'games_played': self.games_played,
        }, path)


class PPOTrainer:
    """Train a Hearts agent using PPO with self-play."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = config.device

        self.network = HeartsNet(hidden_size=config.hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config.ppo_lr)
        self.policy_pool = PolicyPool(max_size=config.policy_pool_size)
        self.games_played = 0

        # CPU copy for fast inference during game generation
        self.inference_net = HeartsNet(hidden_size=config.hidden_size).cpu()
        self.inference_net.load_state_dict(
            {k: v.cpu() for k, v in self.network.state_dict().items()}
        )

    def _sync_inference_net(self):
        """Copy GPU weights to CPU inference network."""
        self.inference_net.load_state_dict(
            {k: v.cpu() for k, v in self.network.state_dict().items()}
        )

    def load_from_dqn(self, checkpoint_path: str):
        """Initialize from a pre-trained DQN checkpoint."""
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        print(f"Loaded DQN weights from {checkpoint_path}")

    def train(self):
        """Main PPO self-play training loop."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        os.makedirs(self.config.log_dir, exist_ok=True)

        best_score = float('inf')
        total_batches = self.config.ppo_games // self.config.games_per_batch

        pbar = tqdm(total=total_batches, desc="PPO Self-Play")

        for batch_num in range(total_batches):
            # Sync CPU inference net with latest GPU weights before each batch
            self._sync_inference_net()

            # Collect rollouts
            rollout_buffer = RolloutBuffer()
            batch_scores = []

            for _ in range(self.config.games_per_batch):
                game = HeartsGame(target_score=200)
                game.deal()

                # Decide whether to use pool opponents
                use_pool = (len(self.policy_pool) > 0 and
                           random.random() < self.config.pool_opponent_prob)

                # Create agents — use CPU inference nets for fast game generation
                main_agent = PPOAgent(self.inference_net, device='cpu')

                if use_pool:
                    opponent_net = HeartsNet(hidden_size=self.config.hidden_size).cpu()
                    self.policy_pool.load_random(opponent_net)
                    opp_agent = PPOAgent(opponent_net, device='cpu')
                    agents = [main_agent, opp_agent, opp_agent, opp_agent]
                else:
                    agents = [main_agent] * 4

                # Pass phase
                if game.phase == 'passing':
                    for i in range(4):
                        state = game.get_state(i)
                        cards = agents[i].choose_pass(
                            list(game.hands[i]), game.pass_direction, state
                        )
                        game.set_pass(i, cards)

                # Play phase — collect experiences for all seats using main network
                hand_experiences = {i: [] for i in range(4)}

                for _ in range(13):
                    for _ in range(4):
                        player = game.get_current_player()
                        state_dict = game.get_state(player)
                        legal = game.get_legal_actions(player)
                        encoded = encode_state(state_dict)
                        mask = get_action_mask(legal)

                        # Use main network for all players' experiences
                        action, log_prob, value = main_agent.get_action_and_value(encoded, mask)
                        card = index_to_card(action)

                        if card not in legal:
                            card = random.choice(legal)
                            action = card_to_index(card)
                            # Recompute log_prob for the corrected action
                            log_prob = -10.0  # low probability, will be corrected by PPO

                        hand_experiences[player].append({
                            'state': encoded,
                            'action': action,
                            'mask': mask,
                            'log_prob': log_prob,
                            'value': value,
                        })

                        game.play_card(player, card)

                # Assign rewards and add to buffer
                hand_scores = game.get_hand_scores()
                batch_scores.append(hand_scores)

                for player in range(4):
                    exps = hand_experiences[player]
                    player_points = hand_scores[player]
                    opponent_avg = sum(s for i, s in enumerate(hand_scores) if i != player) / 3.0
                    hand_reward = -(player_points - opponent_avg) / 26.0

                    for i, exp in enumerate(exps):
                        is_last = (i == len(exps) - 1)
                        reward = hand_reward if is_last else 0.0
                        rollout_buffer.push(
                            exp['state'], exp['action'], exp['mask'],
                            exp['log_prob'], reward, exp['value'], is_last
                        )

                self.games_played += 1

            # PPO update
            total_loss = self._ppo_update(rollout_buffer)

            # Save snapshot to policy pool
            if self.games_played % self.config.snapshot_interval == 0:
                self.policy_pool.save_snapshot(self.network, self.games_played)

            # Evaluate
            if (batch_num + 1) % (self.config.eval_interval // self.config.games_per_batch) == 0:
                metrics = evaluate_against_baseline(
                    self.network, self.device, n_games=self.config.eval_games
                )
                avg_batch_score = np.mean([s[0] for s in batch_scores])
                tqdm.write(
                    f"[Game {self.games_played}] "
                    f"loss={total_loss:.4f} "
                    f"batch_avg={avg_batch_score:.2f} "
                    f"eval_score={metrics['avg_score']:.2f} "
                    f"win_rate={metrics['win_rate']:.1%} "
                    f"pool_size={len(self.policy_pool)}"
                )

                if metrics['avg_score'] < best_score:
                    best_score = metrics['avg_score']
                    self._save_checkpoint('best_ppo.pt')

            # Periodic checkpoint
            if self.games_played % self.config.snapshot_interval == 0:
                self._save_checkpoint(f'ppo_{self.games_played}.pt')

            pbar.update(1)

        pbar.close()
        self._save_checkpoint('final_ppo.pt')
        print(f"PPO training complete. Best avg score: {best_score:.2f}")

    def _ppo_update(self, rollout_buffer: RolloutBuffer) -> float:
        """Perform PPO update on collected rollouts."""
        total_loss = 0.0
        n_updates = 0

        for epoch in range(self.config.ppo_epochs):
            for batch in rollout_buffer.get_batches(
                self.config.gamma, self.config.gae_lambda, self.config.minibatch_size
            ):
                states, actions, masks, old_log_probs, returns, advantages = batch

                states_t = torch.FloatTensor(states).to(self.device)
                actions_t = torch.LongTensor(actions).to(self.device)
                masks_t = torch.FloatTensor(masks).to(self.device)
                old_log_probs_t = torch.FloatTensor(old_log_probs).to(self.device)
                returns_t = torch.FloatTensor(returns).to(self.device)
                advantages_t = torch.FloatTensor(advantages).to(self.device)

                # Forward pass
                logits, values = self.network(states_t, masks_t)
                probs = F.softmax(logits, dim=-1)
                dist = torch.distributions.Categorical(probs)
                new_log_probs = dist.log_prob(actions_t)
                entropy = dist.entropy()

                # Policy loss (clipped PPO)
                ratio = torch.exp(new_log_probs - old_log_probs_t)
                surr1 = ratio * advantages_t
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio,
                                    1 + self.config.clip_ratio) * advantages_t
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = F.mse_loss(values.squeeze(-1), returns_t)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Total loss
                loss = (policy_loss +
                       self.config.value_coef * value_loss +
                       self.config.entropy_coef * entropy_loss)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()
                n_updates += 1

        return total_loss / max(n_updates, 1)

    def _save_checkpoint(self, filename: str):
        path = os.path.join(self.config.checkpoint_dir, filename)
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'games_played': self.games_played,
            'config': self.config,
        }, path)
