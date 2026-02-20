import pytest
from hearts.card import Card, Suit, Rank, full_deck, card_to_index, index_to_card, TWO_OF_CLUBS, QUEEN_OF_SPADES


class TestCard:
    def test_card_creation(self):
        c = Card(Suit.HEARTS, Rank.ACE)
        assert c.suit == Suit.HEARTS
        assert c.rank == Rank.ACE

    def test_card_equality(self):
        c1 = Card(Suit.SPADES, Rank.QUEEN)
        c2 = Card(Suit.SPADES, Rank.QUEEN)
        assert c1 == c2

    def test_card_inequality(self):
        c1 = Card(Suit.HEARTS, Rank.ACE)
        c2 = Card(Suit.HEARTS, Rank.KING)
        assert c1 != c2

    def test_card_ordering(self):
        low = Card(Suit.CLUBS, Rank.TWO)
        high = Card(Suit.CLUBS, Rank.ACE)
        assert low < high

    def test_card_hash(self):
        c1 = Card(Suit.DIAMONDS, Rank.TEN)
        c2 = Card(Suit.DIAMONDS, Rank.TEN)
        assert hash(c1) == hash(c2)
        assert len({c1, c2}) == 1

    def test_penalty_points_heart(self):
        c = Card(Suit.HEARTS, Rank.FIVE)
        assert c.penalty_points == 1
        assert c.is_penalty

    def test_penalty_points_queen_of_spades(self):
        assert QUEEN_OF_SPADES.penalty_points == 13
        assert QUEEN_OF_SPADES.is_penalty

    def test_penalty_points_non_penalty(self):
        c = Card(Suit.CLUBS, Rank.ACE)
        assert c.penalty_points == 0
        assert not c.is_penalty

    def test_repr(self):
        c = Card(Suit.HEARTS, Rank.ACE)
        assert 'A' in repr(c)


class TestDeck:
    def test_full_deck_size(self):
        deck = full_deck()
        assert len(deck) == 52

    def test_full_deck_unique(self):
        deck = full_deck()
        assert len(set(id(c) for c in deck)) == 52

    def test_index_roundtrip(self):
        for card in full_deck():
            idx = card_to_index(card)
            restored = index_to_card(idx)
            assert card == restored

    def test_index_range(self):
        indices = [card_to_index(c) for c in full_deck()]
        assert min(indices) == 0
        assert max(indices) == 51
        assert len(set(indices)) == 52


class TestConstants:
    def test_two_of_clubs(self):
        assert TWO_OF_CLUBS.suit == Suit.CLUBS
        assert TWO_OF_CLUBS.rank == Rank.TWO

    def test_queen_of_spades(self):
        assert QUEEN_OF_SPADES.suit == Suit.SPADES
        assert QUEEN_OF_SPADES.rank == Rank.QUEEN
