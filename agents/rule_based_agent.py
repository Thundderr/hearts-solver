import random

from agents.base import Agent
from hearts.card import Card, Suit, Rank, QUEEN_OF_SPADES
from hearts.passing import PassDirection


class RuleBasedAgent(Agent):
    """Agent using expert heuristics for Hearts play."""

    def choose_pass(self, hand: list[Card], direction: PassDirection, game_state: dict) -> list[Card]:
        to_pass = []

        # 1. Pass the Queen of Spades if we don't have enough spade guards
        if QUEEN_OF_SPADES in hand:
            spade_guards = sum(1 for c in hand if c.suit == Suit.SPADES and c.rank < Rank.QUEEN)
            if spade_guards < 3:
                to_pass.append(QUEEN_OF_SPADES)

        # 2. Pass high spades (Ace, King) — they can catch the Queen
        for rank in (Rank.ACE, Rank.KING):
            if len(to_pass) >= 3:
                break
            card = Card(Suit.SPADES, rank)
            if card in hand and card not in to_pass:
                to_pass.append(card)

        # 3. Pass high hearts
        hearts = sorted([c for c in hand if c.suit == Suit.HEARTS], key=lambda c: c.rank, reverse=True)
        for card in hearts:
            if len(to_pass) >= 3:
                break
            if card not in to_pass:
                to_pass.append(card)

        # 4. Try to void a short suit (pass all cards from shortest non-spade suit)
        if len(to_pass) < 3:
            for suit in (Suit.CLUBS, Suit.DIAMONDS):
                suit_cards = sorted([c for c in hand if c.suit == suit and c not in to_pass],
                                    key=lambda c: c.rank, reverse=True)
                for card in suit_cards:
                    if len(to_pass) >= 3:
                        break
                    to_pass.append(card)

        # 5. Fallback: pass highest remaining cards
        if len(to_pass) < 3:
            remaining = sorted([c for c in hand if c not in to_pass], key=lambda c: c.rank, reverse=True)
            for card in remaining:
                if len(to_pass) >= 3:
                    break
                to_pass.append(card)

        return to_pass[:3]

    def choose_card(self, hand: list[Card], legal_actions: list[Card], game_state: dict) -> Card:
        trick = game_state['current_trick']
        trick_cards = trick['cards']
        led_suit = trick['led_suit']
        is_leading = len(trick_cards) == 0
        is_first_trick = game_state['tricks_played'] == 0 and len(trick_cards) == 0

        if is_leading:
            return self._choose_lead(hand, legal_actions, game_state)

        # Following
        following_suit = any(c.suit == led_suit for c in legal_actions)

        if following_suit:
            return self._choose_follow_suit(legal_actions, trick_cards, led_suit, game_state)
        else:
            return self._choose_discard(legal_actions, game_state)

    def _choose_lead(self, hand: list[Card], legal_actions: list[Card], game_state: dict) -> Card:
        # Lead low non-hearts, non-spades when possible
        safe_cards = [c for c in legal_actions if c.suit not in (Suit.HEARTS, Suit.SPADES)]
        if safe_cards:
            return min(safe_cards, key=lambda c: c.rank)

        # Lead low spades (but not Queen)
        low_spades = [c for c in legal_actions if c.suit == Suit.SPADES and c.rank < Rank.QUEEN]
        if low_spades:
            return min(low_spades, key=lambda c: c.rank)

        # Lead lowest available
        return min(legal_actions, key=lambda c: c.rank)

    def _choose_follow_suit(self, legal_actions: list[Card], trick_cards: list[Card],
                             led_suit: Suit, game_state: dict) -> Card:
        # All legal actions are same suit (must follow)
        trick_penalty = sum(c.penalty_points for c in trick_cards)

        # Find highest card of led suit currently in trick
        highest_in_trick = max((c for c in trick_cards if c.suit == led_suit), key=lambda c: c.rank)

        # Cards that won't win the trick
        under_cards = [c for c in legal_actions if c.rank < highest_in_trick.rank]

        # If no penalty in trick and we're last to play, can take it safely
        if len(trick_cards) == 3 and trick_penalty == 0:
            # Play highest card — take the safe trick
            return max(legal_actions, key=lambda c: c.rank)

        # If penalty cards in trick, try to duck
        if under_cards:
            # Play highest card that still ducks (save low cards for later)
            return max(under_cards, key=lambda c: c.rank)

        # Must win — play lowest (minimize future exposure)
        return min(legal_actions, key=lambda c: c.rank)

    def _choose_discard(self, legal_actions: list[Card], game_state: dict) -> Card:
        # Not following suit — dump penalty cards!

        # 1. Dump Queen of Spades first
        if QUEEN_OF_SPADES in legal_actions:
            return QUEEN_OF_SPADES

        # 2. Dump high hearts
        hearts = sorted([c for c in legal_actions if c.suit == Suit.HEARTS],
                        key=lambda c: c.rank, reverse=True)
        if hearts:
            return hearts[0]

        # 3. Dump high spades (Ace, King)
        high_spades = [c for c in legal_actions if c.suit == Suit.SPADES and c.rank > Rank.QUEEN]
        if high_spades:
            return max(high_spades, key=lambda c: c.rank)

        # 4. Dump highest card from any suit
        return max(legal_actions, key=lambda c: (c.rank, c.suit))
