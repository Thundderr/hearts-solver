import pytest
import random

from hearts.card import Card, Suit, Rank, TWO_OF_CLUBS, QUEEN_OF_SPADES, full_deck
from hearts.trick import Trick
from hearts.passing import PassDirection, get_pass_direction
from hearts.game import HeartsGame


class TestTrick:
    def test_empty_trick(self):
        t = Trick()
        assert t.is_empty
        assert not t.is_complete

    def test_add_cards(self):
        t = Trick()
        t.add_card(0, Card(Suit.CLUBS, Rank.FIVE))
        assert t.led_suit == Suit.CLUBS
        assert not t.is_complete

    def test_complete_trick(self):
        t = Trick()
        t.add_card(0, Card(Suit.CLUBS, Rank.FIVE))
        t.add_card(1, Card(Suit.CLUBS, Rank.TEN))
        t.add_card(2, Card(Suit.CLUBS, Rank.THREE))
        t.add_card(3, Card(Suit.CLUBS, Rank.ACE))
        assert t.is_complete
        assert t.winner == 3  # Ace wins

    def test_off_suit_doesnt_win(self):
        t = Trick()
        t.add_card(0, Card(Suit.CLUBS, Rank.TWO))
        t.add_card(1, Card(Suit.HEARTS, Rank.ACE))  # off suit
        t.add_card(2, Card(Suit.CLUBS, Rank.THREE))
        t.add_card(3, Card(Suit.CLUBS, Rank.FOUR))
        assert t.winner == 3  # 4 of clubs wins (hearts doesn't count)

    def test_trick_points(self):
        t = Trick()
        t.add_card(0, Card(Suit.HEARTS, Rank.TWO))
        t.add_card(1, Card(Suit.HEARTS, Rank.THREE))
        t.add_card(2, Card(Suit.HEARTS, Rank.FOUR))
        t.add_card(3, Card(Suit.HEARTS, Rank.FIVE))
        assert t.points == 4

    def test_queen_of_spades_points(self):
        t = Trick()
        t.add_card(0, Card(Suit.SPADES, Rank.TWO))
        t.add_card(1, QUEEN_OF_SPADES)
        t.add_card(2, Card(Suit.SPADES, Rank.THREE))
        t.add_card(3, Card(Suit.SPADES, Rank.FOUR))
        assert t.points == 13

    def test_winner_not_complete(self):
        t = Trick()
        t.add_card(0, Card(Suit.CLUBS, Rank.FIVE))
        with pytest.raises(ValueError):
            _ = t.winner


class TestPassing:
    def test_pass_direction_cycle(self):
        assert get_pass_direction(0) == PassDirection.LEFT
        assert get_pass_direction(1) == PassDirection.RIGHT
        assert get_pass_direction(2) == PassDirection.ACROSS
        assert get_pass_direction(3) == PassDirection.HOLD
        assert get_pass_direction(4) == PassDirection.LEFT  # cycles

    def test_left_target(self):
        assert PassDirection.LEFT.target(0) == 1
        assert PassDirection.LEFT.target(3) == 0

    def test_right_target(self):
        assert PassDirection.RIGHT.target(0) == 3
        assert PassDirection.RIGHT.target(1) == 0

    def test_across_target(self):
        assert PassDirection.ACROSS.target(0) == 2
        assert PassDirection.ACROSS.target(1) == 3


class TestHeartsGame:
    def setup_method(self):
        random.seed(42)

    def test_deal(self):
        game = HeartsGame()
        game.deal()
        for i in range(4):
            assert len(game.hands[i]) == 13
        # All 52 cards dealt
        all_cards = []
        for h in game.hands:
            all_cards.extend(h)
        assert len(set(all_cards)) == 52

    def test_first_player_has_two_of_clubs(self):
        game = HeartsGame()
        game.deal()
        if game.pass_direction == PassDirection.HOLD:
            leader = game.current_leader
            assert TWO_OF_CLUBS in game.hands[leader]

    def test_must_lead_two_of_clubs(self):
        game = HeartsGame()
        game.deal()
        # Skip to playing phase
        if game.phase == 'passing':
            for i in range(4):
                game.set_pass(i, game.hands[i][:3])
        leader = game.current_leader
        legal = game.get_legal_actions(leader)
        assert legal == [TWO_OF_CLUBS]

    def test_must_follow_suit(self):
        game = HeartsGame()
        game.deal()
        if game.phase == 'passing':
            for i in range(4):
                game.set_pass(i, game.hands[i][:3])

        # Play 2 of clubs
        leader = game.current_leader
        game.play_card(leader, TWO_OF_CLUBS)

        # Next player must follow clubs if they have any
        next_player = game.get_current_player()
        legal = game.get_legal_actions(next_player)
        clubs_in_hand = [c for c in game.hands[next_player] if c.suit == Suit.CLUBS]
        if clubs_in_hand:
            assert all(c.suit == Suit.CLUBS for c in legal)

    def test_illegal_play_raises(self):
        game = HeartsGame()
        game.deal()
        if game.phase == 'passing':
            for i in range(4):
                game.set_pass(i, game.hands[i][:3])
        leader = game.current_leader
        # Try to play wrong card on first trick
        non_two = [c for c in game.hands[leader] if c != TWO_OF_CLUBS][0]
        with pytest.raises(ValueError):
            game.play_card(leader, non_two)

    def test_wrong_player_raises(self):
        game = HeartsGame()
        game.deal()
        if game.phase == 'passing':
            for i in range(4):
                game.set_pass(i, game.hands[i][:3])
        wrong_player = (game.current_leader + 1) % 4
        with pytest.raises(ValueError):
            game.play_card(wrong_player, game.hands[wrong_player][0])

    def test_passing_phase(self):
        # Force hand 0 (left pass)
        game = HeartsGame()
        game.hand_number = 0
        game.deal()
        assert game.phase == 'passing'
        assert game.pass_direction == PassDirection.LEFT

    def test_hold_skips_passing(self):
        game = HeartsGame()
        game.hand_number = 3  # HOLD
        game.deal()
        assert game.phase == 'playing'

    def test_pass_validation(self):
        game = HeartsGame()
        game.hand_number = 0
        game.deal()
        # Try passing wrong number of cards
        with pytest.raises(ValueError):
            game.set_pass(0, game.hands[0][:2])

    def test_full_hand_scores_26(self):
        """Play a complete hand and verify total points = 26."""
        game = HeartsGame()
        game.hand_number = 3  # HOLD to simplify
        game.deal()

        for trick_num in range(13):
            current = game.get_current_player()
            for _ in range(4):
                player = game.get_current_player()
                legal = game.get_legal_actions(player)
                assert len(legal) > 0, f"No legal actions for player {player}"
                game.play_card(player, legal[0])

        assert game.is_hand_over()
        total = sum(game.hand_scores)
        assert total == 26, f"Total points should be 26, got {total}"

    def test_full_game_completes(self):
        """Play a complete game using random moves."""
        game = HeartsGame(target_score=50)  # Lower target for faster test

        for _ in range(100):  # safety limit
            game.deal()

            if game.phase == 'passing':
                for i in range(4):
                    game.set_pass(i, game.hands[i][:3])

            for trick_num in range(13):
                for _ in range(4):
                    player = game.get_current_player()
                    legal = game.get_legal_actions(player)
                    game.play_card(player, random.choice(legal))

            if game.is_game_over():
                break

        assert game.is_game_over()
        winner = game.get_winner()
        assert winner is not None
        assert 0 <= winner <= 3

    def test_hearts_cant_lead_until_broken(self):
        game = HeartsGame()
        game.hand_number = 3
        game.deal()

        # Play first trick normally
        for _ in range(4):
            player = game.get_current_player()
            legal = game.get_legal_actions(player)
            game.play_card(player, legal[0])

        # On subsequent leads, hearts should not be in legal actions
        # (unless player only has hearts)
        if not game.hearts_broken:
            leader = game.get_current_player()
            legal = game.get_legal_actions(leader)
            non_hearts = [c for c in game.hands[leader] if c.suit != Suit.HEARTS]
            if non_hearts:
                assert all(c.suit != Suit.HEARTS for c in legal)


class TestShootingTheMoon:
    def test_moon_shooter_gets_zero(self):
        """Manually set up a hand where player 0 took all penalty cards."""
        game = HeartsGame()
        game.hand_number = 3
        game.deal()

        # Play through the whole hand
        # We can't easily force a moon, so we test the scoring logic directly
        game.hand_scores = [26, 0, 0, 0]
        game.tricks_played = 13
        game.phase = 'playing'
        game._end_hand()

        assert game.hand_scores[0] == 0
        assert game.hand_scores[1] == 26
        assert game.hand_scores[2] == 26
        assert game.hand_scores[3] == 26

    def test_no_moon_normal_scoring(self):
        game = HeartsGame()
        game.hand_scores = [10, 5, 8, 3]
        game.tricks_played = 13
        game.phase = 'playing'
        game._end_hand()

        # Scores should be added to cumulative
        assert game.cumulative_scores[0] == 10
        assert game.cumulative_scores[1] == 5
