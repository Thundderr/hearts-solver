import pytest
import random
import numpy as np
import torch

from hearts.game import HeartsGame
from hearts.card import card_to_index
from models.networks import HeartsNet
from models.encoding import encode_state, get_action_mask, PLAY_STATE_SIZE
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from agents.rule_based_agent import RuleBasedAgent
from training.replay_buffer import ReplayBuffer, RolloutBuffer
from training.self_play import play_game_collect_dqn, evaluate_against_baseline
from training.policy_pool import PolicyPool


class TestEncoding:
    def test_state_shape(self):
        game = HeartsGame()
        game.hand_number = 3
        game.deal()
        state = game.get_state(0)
        encoded = encode_state(state)
        assert encoded.shape == (PLAY_STATE_SIZE,)
        assert encoded.dtype == np.float32

    def test_action_mask(self):
        game = HeartsGame()
        game.hand_number = 3
        game.deal()
        legal = game.get_legal_actions(game.get_current_player())
        mask = get_action_mask(legal)
        assert mask.shape == (52,)
        assert mask.sum() == len(legal)


class TestNetwork:
    def test_forward(self):
        net = HeartsNet()
        state = torch.randn(1, PLAY_STATE_SIZE)
        mask = torch.ones(1, 52)
        logits, value = net(state, mask)
        assert logits.shape == (1, 52)
        assert value.shape == (1, 1)

    def test_masking(self):
        net = HeartsNet()
        state = torch.randn(1, PLAY_STATE_SIZE)
        mask = torch.zeros(1, 52)
        mask[0, 0] = 1  # only card 0 is legal
        logits, _ = net(state, mask)
        probs = torch.softmax(logits, dim=-1)
        assert probs[0, 0].item() > 0.99  # should be ~1.0

    def test_batch(self):
        net = HeartsNet()
        state = torch.randn(32, PLAY_STATE_SIZE)
        mask = torch.ones(32, 52)
        logits, value = net(state, mask)
        assert logits.shape == (32, 52)
        assert value.shape == (32, 1)


class TestReplayBuffer:
    def test_push_and_sample(self):
        buf = ReplayBuffer(100)
        for i in range(50):
            buf.push(
                np.random.randn(PLAY_STATE_SIZE).astype(np.float32),
                i % 52,
                -0.5,
                np.random.randn(PLAY_STATE_SIZE).astype(np.float32),
                i == 49,
                np.ones(52, dtype=np.float32),
                np.ones(52, dtype=np.float32),
            )
        assert len(buf) == 50
        states, actions, rewards, next_s, dones, masks, next_m = buf.sample(16)
        assert states.shape == (16, PLAY_STATE_SIZE)
        assert actions.shape == (16,)


class TestRolloutBuffer:
    def test_get_batches(self):
        buf = RolloutBuffer()
        for i in range(100):
            buf.push(
                np.random.randn(PLAY_STATE_SIZE).astype(np.float32),
                i % 52,
                np.ones(52, dtype=np.float32),
                -1.0,
                -0.1 if i < 99 else -5.0,
                0.5,
                i == 99,
            )
        batches = list(buf.get_batches(gamma=0.99, gae_lambda=0.95, batch_size=32))
        assert len(batches) > 0
        states, actions, masks, log_probs, returns, advantages = batches[0]
        assert states.shape[1] == PLAY_STATE_SIZE


class TestSelfPlay:
    def test_dqn_collection(self):
        random.seed(42)
        net = HeartsNet()
        agent = DQNAgent(net, epsilon=1.0)
        agents = [agent] + [RuleBasedAgent() for _ in range(3)]
        game = HeartsGame()
        transitions = play_game_collect_dqn(game, agents)
        # 4 players × 13 tricks = 52 transitions
        assert len(transitions) == 52

    def test_evaluation(self):
        random.seed(42)
        net = HeartsNet()
        metrics = evaluate_against_baseline(net, 'cpu', n_games=20)
        assert 'avg_score' in metrics
        assert 'win_rate' in metrics
        assert 0 <= metrics['win_rate'] <= 1


class TestPolicyPool:
    def test_save_and_load(self):
        pool = PolicyPool(max_size=5)
        net = HeartsNet()
        pool.save_snapshot(net, 100)
        pool.save_snapshot(net, 200)
        assert len(pool) == 2

        # Load random
        net2 = HeartsNet()
        pool.load_random(net2)
        # Should not crash
