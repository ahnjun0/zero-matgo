from enum import Enum, auto


class CardType(Enum):
    KWANG = auto()  # bright (광)
    YUL = auto()    # animal (열끗)
    TTI = auto()    # ribbon (띠)
    PI = auto()     # junk (피)
    DUMMY = auto()  # pass ticket handed out after a bomb; not a real card


class CardCode(Enum):
    """Special attributes used by the scoring rules."""
    NORMAL = 0
    BI_KWANG = 1     # December bright: three brights including it score 2, not 3
    GODORI = 2       # the three bird cards (Feb, Apr, Aug)
    HONG_DAN = 3     # red-poem ribbons
    CHO_DAN = 4      # plain red ribbons
    CHUNG_DAN = 5    # blue ribbons
    SSANG_PI = 6     # double junk, counts as two junk cards


# ---------------------------------------------------------------------------
# Action space (53 discrete actions)
# ---------------------------------------------------------------------------
NUM_CARDS = 48
NUM_ACTIONS = 53

# 0..47: play the card with that id from the hand (PLAY_CARD phase)
ACTION_SELECT_LEFT = 48   # SELECT_FLOOR: take the matching floor card with the lower id
ACTION_SELECT_RIGHT = 49  # SELECT_FLOOR: take the matching floor card with the higher id
ACTION_GO = 50            # GO_STOP: keep playing
ACTION_STOP = 51          # GO_STOP: end the game and collect the payout
ACTION_PASS = 52          # PLAY_CARD: spend a pass ticket (flip from the deck only)
