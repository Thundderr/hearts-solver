import numpy as np

from hearts.card import Card, Suit, card_to_index

# State vector sizes
CARD_DIM = 52
SUIT_DIM = 4
NUM_PLAYERS = 4

# Feature sizes
HAND_SIZE = 52           # binary: cards in hand
PLAYED_SIZE = 52         # binary: all cards played this hand
TRICK_SIZE = 52          # binary: cards in current trick
POSITION_SIZE = 4        # one-hot: playing 1st/2nd/3rd/4th
LEAD_SUIT_SIZE = 4       # one-hot: suit led this trick
HEARTS_BROKEN_SIZE = 1   # boolean
POINTS_SELF_SIZE = 1     # normalized points taken (self)
POINTS_OTHERS_SIZE = 3   # normalized points taken (others)
TRICK_NUM_SIZE = 1       # normalized trick number
VOID_SIGNALS_SIZE = 12   # 3 opponents × 4 suits
GAME_SCORES_SIZE = 4     # cumulative scores normalized

PLAY_STATE_SIZE = (HAND_SIZE + PLAYED_SIZE + TRICK_SIZE + POSITION_SIZE +
                   LEAD_SUIT_SIZE + HEARTS_BROKEN_SIZE + POINTS_SELF_SIZE +
                   POINTS_OTHERS_SIZE + TRICK_NUM_SIZE + VOID_SIGNALS_SIZE +
                   GAME_SCORES_SIZE)
# = 52+52+52+4+4+1+1+3+1+12+4 = 186

# Pass state is simpler: just hand + game scores + direction
PASS_DIRECTION_SIZE = 4
PASS_STATE_SIZE = HAND_SIZE + GAME_SCORES_SIZE + PASS_DIRECTION_SIZE  # 52+4+4 = 60


def _cards_to_binary(cards: list[Card]) -> np.ndarray:
    """Convert a list of cards to a 52-dim binary vector."""
    vec = np.zeros(CARD_DIM, dtype=np.float32)
    for card in cards:
        vec[card_to_index(card)] = 1.0
    return vec


def encode_state(game_state: dict) -> np.ndarray:
    """Encode a game state dict into a flat feature vector for the neural network.

    Returns a numpy array of shape (PLAY_STATE_SIZE,).
    """
    player = game_state['player']
    features = []

    # Cards in hand (52)
    features.append(_cards_to_binary(game_state['hand']))

    # All cards played this hand (52)
    features.append(_cards_to_binary(game_state['played_cards']))

    # Cards in current trick (52)
    features.append(_cards_to_binary(game_state['current_trick']['cards']))

    # Trick position (4) — one-hot
    position = np.zeros(POSITION_SIZE, dtype=np.float32)
    pos_idx = game_state['trick_position']
    position[pos_idx] = 1.0
    features.append(position)

    # Lead suit (4) — one-hot (zeros if leading)
    lead_suit = np.zeros(LEAD_SUIT_SIZE, dtype=np.float32)
    led = game_state['current_trick']['led_suit']
    if led is not None:
        lead_suit[int(led)] = 1.0
    features.append(lead_suit)

    # Hearts broken (1)
    features.append(np.array([float(game_state['hearts_broken'])], dtype=np.float32))

    # Points taken — self (1) normalized by 26
    features.append(np.array([game_state['hand_scores'][player] / 26.0], dtype=np.float32))

    # Points taken — others (3) normalized by 26, in relative order
    others_points = np.zeros(3, dtype=np.float32)
    for i, offset in enumerate([1, 2, 3]):
        other = (player + offset) % 4
        others_points[i] = game_state['hand_scores'][other] / 26.0
    features.append(others_points)

    # Trick number (1) normalized by 13
    features.append(np.array([game_state['tricks_played'] / 13.0], dtype=np.float32))

    # Void signals (12) — 3 opponents × 4 suits
    void_flat = np.zeros(VOID_SIGNALS_SIZE, dtype=np.float32)
    for i, offset in enumerate([1, 2, 3]):
        other = (player + offset) % 4
        for s in range(4):
            void_flat[i * 4 + s] = float(game_state['void_signals'][other][s])
    features.append(void_flat)

    # Cumulative game scores (4) normalized by 100, in relative order
    scores = np.zeros(GAME_SCORES_SIZE, dtype=np.float32)
    for i in range(4):
        idx = (player + i) % 4
        scores[i] = game_state['cumulative_scores'][idx] / 100.0
    features.append(scores)

    return np.concatenate(features)


def encode_pass_state(game_state: dict) -> np.ndarray:
    """Encode state for the passing phase.

    Returns a numpy array of shape (PASS_STATE_SIZE,).
    """
    player = game_state['player']
    features = []

    # Cards in hand (52)
    features.append(_cards_to_binary(game_state['hand']))

    # Cumulative game scores (4)
    scores = np.zeros(GAME_SCORES_SIZE, dtype=np.float32)
    for i in range(4):
        idx = (player + i) % 4
        scores[i] = game_state['cumulative_scores'][idx] / 100.0
    features.append(scores)

    # Pass direction (4) — one-hot
    direction = np.zeros(PASS_DIRECTION_SIZE, dtype=np.float32)
    direction[int(game_state['pass_direction'])] = 1.0
    features.append(direction)

    return np.concatenate(features)


def get_action_mask(legal_actions: list[Card]) -> np.ndarray:
    """Create a mask of legal actions (1.0 for legal, 0.0 for illegal)."""
    mask = np.zeros(CARD_DIM, dtype=np.float32)
    for card in legal_actions:
        mask[card_to_index(card)] = 1.0
    return mask
