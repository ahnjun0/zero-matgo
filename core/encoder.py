from typing import Optional

import numpy as np

from .card import FULL_DECK
from .consts import CardType, NUM_CARDS
from .game_state import GameState, GamePhase


class ObservationEncoder:
    """Encode what one player can see as a ``(32, 48)`` array: channels x card id.

    Every card is one token with 32 features. The opponent's hand and the deck order
    are never read, so the encoding of a state does not change when those are
    reshuffled (``tests/test_encoder.py`` checks this).

    Not encoded: the number of pass tickets either player holds, shake/bomb
    multipliers and ppeok counts. See the limitations section of the README.
    """

    # [0-4] where the card is (binary)
    C_MY_HAND = 0
    C_FLOOR = 1
    C_MY_COLLECTED = 2
    C_OP_COLLECTED = 3
    C_OP_OPEN = 4       # reserved, always zero

    # [5-10] scalars, broadcast to all 48 card tokens
    C_MY_SCORE = 5      # score / 50, clipped to 1
    C_MY_GO_COUNT = 6   # go count / 10, clipped to 1
    C_MY_GUKJIN = 7     # 1 if my gukjin is counted as double junk
    C_OP_SCORE = 8
    C_OP_GO_COUNT = 9
    C_OP_GUKJIN = 10

    # [11-12] SELECT_FLOOR candidates: the cards that actions 48 and 49 would take
    C_SELECT_LEFT = 11
    C_SELECT_RIGHT = 12

    # [13-15] phase one-hot, broadcast
    C_PHASE_PLAY = 13
    C_PHASE_SELECT = 14
    C_PHASE_GOSTOP = 15

    # [16-27] month one-hot, [28-31] type one-hot (static per card)
    C_MONTH_START = 16
    C_TYPE_KWANG = 28
    C_TYPE_YUL = 29
    C_TYPE_TTI = 30
    C_TYPE_PI = 31

    TOTAL_CHANNELS = 32

    _BASE_TEMPLATE = None

    @classmethod
    def _init_base_template(cls):
        """Build the static month/type channels once."""
        if cls._BASE_TEMPLATE is None:
            template = np.zeros((NUM_CARDS, cls.TOTAL_CHANNELS), dtype=np.float32)
            type_to_idx = {CardType.KWANG: 0, CardType.YUL: 1, CardType.TTI: 2, CardType.PI: 3}
            for card in FULL_DECK:
                template[card.id, cls.C_MONTH_START + card.month - 1] = 1.0
                template[card.id, cls.C_TYPE_KWANG + type_to_idx[card.type]] = 1.0
            cls._BASE_TEMPLATE = template

    @staticmethod
    def encode(state: GameState, player: Optional[int] = None) -> np.ndarray:
        """Observation of ``player`` (default: the player to move)."""
        enc = ObservationEncoder
        enc._init_base_template()
        obs = enc._BASE_TEMPLATE.copy()

        my_idx = state.turn if player is None else player
        me = state.players[my_idx]
        op = state.players[1 - my_idx]

        for card in me.hand:
            # Pass tickets have id -1 and are not cards; indexing with -1 would mark card 47.
            if not card.is_dummy:
                obs[card.id, enc.C_MY_HAND] = 1.0
        for card in state.floor:
            obs[card.id, enc.C_FLOOR] = 1.0
        for card in me.collected:
            obs[card.id, enc.C_MY_COLLECTED] = 1.0
        for card in op.collected:
            obs[card.id, enc.C_OP_COLLECTED] = 1.0

        obs[:, enc.C_MY_SCORE] = min(me.score / 50.0, 1.0)
        obs[:, enc.C_MY_GO_COUNT] = min(me.go_count / 10.0, 1.0)
        obs[:, enc.C_MY_GUKJIN] = 1.0 if me.gukjin_is_pi else 0.0
        obs[:, enc.C_OP_SCORE] = min(op.score / 50.0, 1.0)
        obs[:, enc.C_OP_GO_COUNT] = min(op.go_count / 10.0, 1.0)
        obs[:, enc.C_OP_GUKJIN] = 1.0 if op.gukjin_is_pi else 0.0

        if state.phase == GamePhase.SELECT_FLOOR and state.pending_hand_card:
            target_month = state.pending_hand_card.month
            matches = sorted((c for c in state.floor if c.month == target_month), key=lambda c: c.id)
            if len(matches) >= 1:
                obs[matches[0].id, enc.C_SELECT_LEFT] = 1.0
            if len(matches) >= 2:
                obs[matches[1].id, enc.C_SELECT_RIGHT] = 1.0

        if state.phase == GamePhase.PLAY_CARD:
            obs[:, enc.C_PHASE_PLAY] = 1.0
        elif state.phase == GamePhase.SELECT_FLOOR:
            obs[:, enc.C_PHASE_SELECT] = 1.0
        elif state.phase == GamePhase.GO_STOP:
            obs[:, enc.C_PHASE_GOSTOP] = 1.0

        return obs.transpose(1, 0)  # (32, 48)
