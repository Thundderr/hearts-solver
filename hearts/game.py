import random
from copy import deepcopy

from hearts.card import Card, Suit, Rank, full_deck, TWO_OF_CLUBS, QUEEN_OF_SPADES
from hearts.trick import Trick
from hearts.passing import PassDirection, get_pass_direction


class HeartsGame:
    """Full Hearts game engine supporting multiple hands until 100 points."""

    def __init__(self, target_score: int = 100):
        self.target_score = target_score
        self.cumulative_scores = [0, 0, 0, 0]
        self.hand_number = 0

        # Per-hand state
        self.hands: list[list[Card]] = [[] for _ in range(4)]
        self.hand_scores: list[int] = [0, 0, 0, 0]
        self.tricks_taken: list[list[Trick]] = [[] for _ in range(4)]
        self.current_trick = Trick()
        self.tricks_played = 0
        self.hearts_broken = False
        self.current_leader = 0
        self.played_cards: list[Card] = []
        self.void_signals: list[list[bool]] = [[False] * 4 for _ in range(4)]  # [player][suit]

        # Phase tracking
        self.phase = 'dealing'  # dealing, passing, playing, hand_over, game_over
        self.pass_direction = PassDirection.HOLD
        self.pending_passes: list[list[Card] | None] = [None] * 4

    # ------------------------------------------------------------------ #
    #  Dealing
    # ------------------------------------------------------------------ #

    def deal(self):
        """Shuffle and deal 13 cards to each player. Starts a new hand."""
        deck = full_deck()
        random.shuffle(deck)
        self.hands = [sorted(deck[i * 13:(i + 1) * 13]) for i in range(4)]
        self.hand_scores = [0, 0, 0, 0]
        self.tricks_taken = [[] for _ in range(4)]
        self.current_trick = Trick()
        self.tricks_played = 0
        self.hearts_broken = False
        self.played_cards = []
        self.void_signals = [[False] * 4 for _ in range(4)]
        self.pending_passes = [None] * 4

        self.pass_direction = get_pass_direction(self.hand_number)
        if self.pass_direction == PassDirection.HOLD:
            self.phase = 'playing'
            self._find_first_leader()
        else:
            self.phase = 'passing'

    # ------------------------------------------------------------------ #
    #  Passing
    # ------------------------------------------------------------------ #

    def set_pass(self, player: int, cards: list[Card]):
        """Set the 3 cards that a player wants to pass."""
        if self.phase != 'passing':
            raise ValueError("Not in passing phase")
        if len(cards) != 3:
            raise ValueError("Must pass exactly 3 cards")
        for card in cards:
            if card not in self.hands[player]:
                raise ValueError(f"Player {player} does not have {card}")
        self.pending_passes[player] = list(cards)

        if all(p is not None for p in self.pending_passes):
            self._execute_passes()

    def _execute_passes(self):
        """Execute all pending passes simultaneously."""
        # Remove passed cards from hands
        outgoing = [list(p) for p in self.pending_passes]
        for player in range(4):
            for card in outgoing[player]:
                self.hands[player].remove(card)

        # Add received cards to hands
        for player in range(4):
            target = self.pass_direction.target(player)
            self.hands[target].extend(outgoing[player])

        # Re-sort hands
        for player in range(4):
            self.hands[player].sort()

        self.pending_passes = [None] * 4
        self.phase = 'playing'
        self._find_first_leader()

    def _find_first_leader(self):
        """Find the player with the 2 of clubs."""
        for i in range(4):
            if TWO_OF_CLUBS in self.hands[i]:
                self.current_leader = i
                return
        raise RuntimeError("No player has the 2 of clubs")

    # ------------------------------------------------------------------ #
    #  Playing
    # ------------------------------------------------------------------ #

    def get_current_player(self) -> int:
        """Return the index of the player whose turn it is."""
        if self.current_trick.is_empty:
            return self.current_leader
        n_played = len(self.current_trick.cards)
        return (self.current_leader + n_played) % 4

    def get_legal_actions(self, player: int) -> list[Card]:
        """Return the list of legal cards the player can play."""
        if self.phase != 'playing':
            return []
        if player != self.get_current_player():
            return []

        hand = self.hands[player]
        is_first_trick = self.tricks_played == 0
        is_leading = self.current_trick.is_empty

        # First card of the game must be 2 of clubs
        if is_first_trick and is_leading:
            return [TWO_OF_CLUBS]

        if is_leading:
            # Can't lead hearts until broken (unless only hearts remain)
            non_hearts = [c for c in hand if c.suit != Suit.HEARTS]
            if non_hearts and not self.hearts_broken:
                return non_hearts
            return list(hand)

        # Must follow suit if possible
        led_suit = self.current_trick.led_suit
        same_suit = [c for c in hand if c.suit == led_suit]
        if same_suit:
            return same_suit

        # Can't play penalty cards on the first trick (unless no choice)
        if is_first_trick:
            non_penalty = [c for c in hand if not c.is_penalty]
            if non_penalty:
                return non_penalty

        return list(hand)

    def play_card(self, player: int, card: Card):
        """Play a card from the given player's hand."""
        if self.phase != 'playing':
            raise ValueError(f"Not in playing phase (phase={self.phase})")
        if player != self.get_current_player():
            raise ValueError(f"Not player {player}'s turn")
        legal = self.get_legal_actions(player)
        if card not in legal:
            raise ValueError(f"{card} is not a legal play. Legal: {legal}")

        # Track void signals
        if self.current_trick.led_suit and card.suit != self.current_trick.led_suit:
            self.void_signals[player][self.current_trick.led_suit] = True

        # Track hearts broken
        if card.suit == Suit.HEARTS:
            self.hearts_broken = True

        # Play the card
        self.hands[player].remove(card)
        self.current_trick.add_card(player, card)
        self.played_cards.append(card)

        # If trick is complete, resolve it
        if self.current_trick.is_complete:
            self._resolve_trick()

    def _resolve_trick(self):
        """Resolve a completed trick: assign points and determine next leader."""
        trick = self.current_trick
        winner = trick.winner
        points = trick.points

        self.hand_scores[winner] += points
        self.tricks_taken[winner].append(trick)
        self.current_leader = winner
        self.tricks_played += 1

        if self.tricks_played == 13:
            self._end_hand()
        else:
            self.current_trick = Trick()

    def _end_hand(self):
        """End the current hand: handle shooting the moon and update scores."""
        # Check for shooting the moon
        moon_shooter = None
        for i in range(4):
            if self.hand_scores[i] == 26:
                moon_shooter = i
                break

        if moon_shooter is not None:
            # Shooter gets 0, everyone else gets +26
            for i in range(4):
                if i == moon_shooter:
                    self.hand_scores[i] = 0
                else:
                    self.hand_scores[i] = 26

        # Update cumulative scores
        for i in range(4):
            self.cumulative_scores[i] += self.hand_scores[i]

        self.hand_number += 1

        if any(s >= self.target_score for s in self.cumulative_scores):
            self.phase = 'game_over'
        else:
            self.phase = 'hand_over'

    # ------------------------------------------------------------------ #
    #  State queries
    # ------------------------------------------------------------------ #

    def get_state(self, player: int) -> dict:
        """Return the observable game state from the given player's perspective.

        This is what an agent sees — no hidden information about other hands.
        """
        # Relative player indices (self=0, left=1, across=2, right=3)
        rel = lambda p: (p - player) % 4

        return {
            'player': player,
            'hand': list(self.hands[player]),
            'hand_size': [len(self.hands[i]) for i in range(4)],
            'phase': self.phase,
            'pass_direction': self.pass_direction,
            'current_trick': {
                'cards': list(self.current_trick.cards),
                'players': list(self.current_trick.players),
                'led_suit': self.current_trick.led_suit,
            },
            'current_player': self.get_current_player() if self.phase == 'playing' else None,
            'current_leader': self.current_leader,
            'tricks_played': self.tricks_played,
            'hearts_broken': self.hearts_broken,
            'played_cards': list(self.played_cards),
            'hand_scores': list(self.hand_scores),
            'cumulative_scores': list(self.cumulative_scores),
            'void_signals': [list(v) for v in self.void_signals],
            'legal_actions': self.get_legal_actions(player),
            'trick_position': len(self.current_trick.cards),  # 0=leading, 1-3=following
        }

    def is_hand_over(self) -> bool:
        return self.phase in ('hand_over', 'game_over')

    def is_game_over(self) -> bool:
        return self.phase == 'game_over'

    def get_winner(self) -> int | None:
        """Return the winning player (lowest cumulative score), or None if game is not over."""
        if not self.is_game_over():
            return None
        min_score = min(self.cumulative_scores)
        return self.cumulative_scores.index(min_score)

    def get_scores(self) -> list[int]:
        return list(self.cumulative_scores)

    def get_hand_scores(self) -> list[int]:
        return list(self.hand_scores)
