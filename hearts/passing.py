from enum import IntEnum


class PassDirection(IntEnum):
    LEFT = 0    # pass to player (i+1) % 4
    RIGHT = 1   # pass to player (i+3) % 4
    ACROSS = 2  # pass to player (i+2) % 4
    HOLD = 3    # no passing

    def target(self, player_index: int) -> int:
        """Return the index of the player this player passes to."""
        offsets = {
            PassDirection.LEFT: 1,
            PassDirection.RIGHT: 3,
            PassDirection.ACROSS: 2,
            PassDirection.HOLD: 0,
        }
        return (player_index + offsets[self]) % 4


def get_pass_direction(hand_number: int) -> PassDirection:
    """Return the pass direction for the given hand number (0-indexed)."""
    return PassDirection(hand_number % 4)
