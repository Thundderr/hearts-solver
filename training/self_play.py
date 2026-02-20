import random
from typing import Optional

import numpy as np

from hearts.game import HeartsGame
from hearts.card import card_to_index
from agents.base import Agent
from agents.rule_based_agent import RuleBasedAgent
from models.encoding import encode_state, get_action_mask


def play_hand(game: HeartsGame, agents: list[Agent]):
    """Play a single hand, return per-player experience lists.

    Each experience entry is (state, action, mask) — rewards assigned after hand.
    """
    game.deal()

    # Handle passing
    if game.phase == 'passing':
        for i in range(4):
            state = game.get_state(i)
            cards = agents[i].choose_pass(list(game.hands[i]), game.pass_direction, state)
            game.set_pass(i, cards)

    # Collect experiences per player
    experiences = {i: [] for i in range(4)}

    # Play all 13 tricks
    for _ in range(13):
        for _ in range(4):
            player = game.get_current_player()
            state = game.get_state(player)
            legal = game.get_legal_actions(player)
            card = agents[player].choose_card(list(game.hands[player]), legal, state)

            # Store experience
            encoded_state = encode_state(state)
            action = card_to_index(card)
            mask = get_action_mask(legal)
            experiences[player].append((encoded_state, action, mask))

            game.play_card(player, card)

    return experiences


def play_game_collect_dqn(game: HeartsGame, agents: list[Agent]):
    """Play one full hand and return DQN transitions.

    Returns list of (state, action, reward, next_state, done, mask, next_mask) tuples.
    """
    experiences = play_hand(game, agents)
    hand_scores = game.get_hand_scores()
    transitions = []

    for player in range(4):
        exps = experiences[player]
        # Reward: negative of points taken, relative to average opponent
        player_points = hand_scores[player]
        opponent_avg = sum(s for i, s in enumerate(hand_scores) if i != player) / 3.0
        hand_reward = -(player_points - opponent_avg) / 26.0  # normalize

        for i, (state, action, mask) in enumerate(exps):
            is_last = (i == len(exps) - 1)
            if is_last:
                next_state = np.zeros_like(state)
                next_mask = np.ones(52, dtype=np.float32)
                reward = hand_reward
                done = True
            else:
                next_state = exps[i + 1][0]
                next_mask = exps[i + 1][2]
                reward = 0.0  # intermediate reward is 0
                done = False

            transitions.append((state, action, reward, next_state, done, mask, next_mask))

    return transitions


def play_game_collect_ppo(game: HeartsGame, agents: list, ppo_agent_fn):
    """Play one full hand and return PPO rollout data.

    Args:
        game: HeartsGame instance
        agents: list of 4 agents (PPOAgent instances)
        ppo_agent_fn: function(state, mask) -> (action, log_prob, value)

    Returns list of dicts per player with keys: states, actions, masks, log_probs, values, rewards, dones
    """
    game.deal()

    if game.phase == 'passing':
        for i in range(4):
            state = game.get_state(i)
            cards = agents[i].choose_pass(list(game.hands[i]), game.pass_direction, state)
            game.set_pass(i, cards)

    rollouts = {i: {'states': [], 'actions': [], 'masks': [], 'log_probs': [], 'values': []}
                for i in range(4)}

    for _ in range(13):
        for _ in range(4):
            player = game.get_current_player()
            state_dict = game.get_state(player)
            legal = game.get_legal_actions(player)
            encoded = encode_state(state_dict)
            mask = get_action_mask(legal)

            action, log_prob, value = ppo_agent_fn(encoded, mask)
            card = agents[player].choose_card.__self__  # not used, we play via action
            from hearts.card import index_to_card
            card = index_to_card(action)

            # Verify legality — if action is illegal (shouldn't happen), pick random legal
            if card not in legal:
                card = random.choice(legal)
                action = card_to_index(card)

            rollouts[player]['states'].append(encoded)
            rollouts[player]['actions'].append(action)
            rollouts[player]['masks'].append(mask)
            rollouts[player]['log_probs'].append(log_prob)
            rollouts[player]['values'].append(value)

            game.play_card(player, card)

    # Assign rewards
    hand_scores = game.get_hand_scores()
    result = []
    for player in range(4):
        r = rollouts[player]
        n = len(r['states'])
        player_points = hand_scores[player]
        opponent_avg = sum(s for i, s in enumerate(hand_scores) if i != player) / 3.0
        hand_reward = -(player_points - opponent_avg) / 26.0

        rewards = [0.0] * n
        dones = [False] * n
        if n > 0:
            rewards[-1] = hand_reward
            dones[-1] = True

        r['rewards'] = rewards
        r['dones'] = dones
        result.append(r)

    return result


def evaluate_against_baseline(network, device: str, n_games: int = 1000) -> dict:
    """Evaluate a network against 3 rule-based agents.

    Returns dict with avg_score, win_rate, avg_opponent_score.
    """
    from agents.ppo_agent import PPOAgent
    from models.networks import HeartsNet

    # Use a CPU copy for evaluation (fast single-sample inference)
    eval_net = HeartsNet()
    eval_net.load_state_dict({k: v.cpu() for k, v in network.state_dict().items()})
    eval_net.eval()
    agent = PPOAgent(eval_net, device='cpu', deterministic=True)
    baselines = [RuleBasedAgent() for _ in range(3)]
    agents = [agent] + baselines

    total_score = 0
    total_opp_score = 0
    wins = 0

    for _ in range(n_games):
        game = HeartsGame(target_score=200)  # high target = play one hand
        game.deal()

        if game.phase == 'passing':
            for i in range(4):
                state = game.get_state(i)
                cards = agents[i].choose_pass(list(game.hands[i]), game.pass_direction, state)
                game.set_pass(i, cards)

        for _ in range(13):
            for _ in range(4):
                player = game.get_current_player()
                state = game.get_state(player)
                legal = game.get_legal_actions(player)
                card = agents[player].choose_card(list(game.hands[player]), legal, state)
                game.play_card(player, card)

        scores = game.get_hand_scores()
        total_score += scores[0]
        total_opp_score += sum(scores[1:]) / 3.0
        if scores[0] == min(scores):
            wins += 1

    return {
        'avg_score': total_score / n_games,
        'avg_opponent_score': total_opp_score / n_games,
        'win_rate': wins / n_games,
    }
