from hearts.card import Card, Suit


class Trick:
    """Represents a single trick in a Hearts game."""

    __slots__ = ('cards', 'players', 'led_suit')

    def __init__(self):
        self.cards: list[Card] = []
        self.players: list[int] = []
        self.led_suit: Suit | None = None

    def add_card(self, player: int, card: Card):
        if not self.cards:
            self.led_suit = card.suit
        self.cards.append(card)
        self.players.append(player)

    @property
    def is_complete(self) -> bool:
        return len(self.cards) == 4

    @property
    def is_empty(self) -> bool:
        return len(self.cards) == 0

    @property
    def winner(self) -> int:
        """Return the player index who won this trick."""
        if not self.is_complete:
            raise ValueError("Trick is not complete")
        best_idx = 0
        for i in range(1, 4):
            card = self.cards[i]
            if card.suit == self.led_suit and (
                self.cards[best_idx].suit != self.led_suit
                or card.rank > self.cards[best_idx].rank
            ):
                best_idx = i
        return self.players[best_idx]

    @property
    def points(self) -> int:
        return sum(card.penalty_points for card in self.cards)

    @property
    def has_penalty(self) -> bool:
        return any(card.is_penalty for card in self.cards)

    def __repr__(self):
        card_strs = [f'P{p}:{c}' for p, c in zip(self.players, self.cards)]
        return f"Trick({', '.join(card_strs)})"
