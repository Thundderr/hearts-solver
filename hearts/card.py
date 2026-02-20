from enum import IntEnum
from functools import total_ordering


class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

    def __repr__(self):
        return self.name

    @property
    def symbol(self):
        return {
            Suit.CLUBS: '\u2663',
            Suit.DIAMONDS: '\u2666',
            Suit.HEARTS: '\u2665',
            Suit.SPADES: '\u2660',
        }[self]


class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

    def __repr__(self):
        return self.name

    @property
    def symbol(self):
        if self.value <= 10:
            return str(self.value)
        return {Rank.JACK: 'J', Rank.QUEEN: 'Q', Rank.KING: 'K', Rank.ACE: 'A'}[self]


@total_ordering
class Card:
    __slots__ = ('suit', 'rank', '_index')

    def __init__(self, suit: Suit, rank: Rank):
        self.suit = suit
        self.rank = rank
        self._index = suit.value * 13 + (rank.value - 2)

    @property
    def index(self) -> int:
        return self._index

    @property
    def penalty_points(self) -> int:
        if self.suit == Suit.HEARTS:
            return 1
        if self.suit == Suit.SPADES and self.rank == Rank.QUEEN:
            return 13
        return 0

    @property
    def is_penalty(self) -> bool:
        return self.penalty_points > 0

    def __eq__(self, other):
        if not isinstance(other, Card):
            return NotImplemented
        return self._index == other._index

    def __lt__(self, other):
        if not isinstance(other, Card):
            return NotImplemented
        return self._index < other._index

    def __hash__(self):
        return self._index

    def __repr__(self):
        return f'{self.rank.symbol}{self.suit.symbol}'


# Pre-built deck and lookup tables
_ALL_CARDS = tuple(
    Card(suit, rank)
    for suit in Suit
    for rank in Rank
)

_INDEX_TO_CARD = {card.index: card for card in _ALL_CARDS}

# Notable cards
TWO_OF_CLUBS = Card(Suit.CLUBS, Rank.TWO)
QUEEN_OF_SPADES = Card(Suit.SPADES, Rank.QUEEN)


def full_deck() -> list['Card']:
    return list(_ALL_CARDS)


def card_to_index(card: Card) -> int:
    return card.index


def index_to_card(idx: int) -> Card:
    return _INDEX_TO_CARD[idx]
