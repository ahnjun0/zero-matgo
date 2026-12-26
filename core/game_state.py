from enum import IntEnum
from dataclasses import dataclass, field
from typing import List, Optional

from .card import Card


class GamePhase(IntEnum):
    """Decision type the player to move is facing. It selects the legal action range."""
    PLAY_CARD = 0       # actions 0..47 (and 52 when holding a pass ticket)
    SELECT_FLOOR = 1    # actions 48..49: two floor cards match the played card
    GO_STOP = 2         # actions 50..51: 7+ points, continue or cash out
    GAME_OVER = 3


@dataclass
class PlayerState:
    hand: List[Card] = field(default_factory=list)
    collected: List[Card] = field(default_factory=list)

    score: int = 0              # current score of the collected cards
    go_count: int = 0           # number of times this player called go
    last_go_score: int = 0      # score at the last go; another go/stop needs a higher score

    shake_count: int = 0        # each count doubles the payout (only bombs raise it)
    bomb_count: int = 0
    ppeok_count: int = 0        # three ppeoks win the game outright

    gukjin_is_pi: bool = False  # September animal converted to double junk (irreversible)

    def __repr__(self):
        return f"<Player score={self.score}, hand={len(self.hand)}, collected={len(self.collected)}>"

    def clone(self) -> "PlayerState":
        new_p = PlayerState()
        new_p.hand = self.hand[:]
        new_p.collected = self.collected[:]
        new_p.score = self.score
        new_p.go_count = self.go_count
        new_p.last_go_score = self.last_go_score
        new_p.shake_count = self.shake_count
        new_p.bomb_count = self.bomb_count
        new_p.ppeok_count = self.ppeok_count
        new_p.gukjin_is_pi = self.gukjin_is_pi
        return new_p


@dataclass
class GameState:
    """Complete state of one game, including the information hidden from each player.

    The MCTS clones this object thousands of times per move, so ``clone`` copies the
    lists by hand instead of using ``deepcopy``. Card objects are immutable and shared.
    """
    turn: int = 0                              # index of the player to move
    phase: GamePhase = GamePhase.PLAY_CARD

    players: List[PlayerState] = field(default_factory=lambda: [PlayerState(), PlayerState()])
    floor: List[Card] = field(default_factory=list)   # face-up cards
    deck: List[Card] = field(default_factory=list)    # face-down draw pile; the top is the last element

    # Card played from the hand while its owner chooses between two matching floor cards.
    pending_hand_card: Optional[Card] = None

    # ppeok_owners[month] is the player who created the three-card stack of that month, or -1.
    ppeok_owners: List[int] = field(default_factory=lambda: [-1] * 13)

    winner: Optional[int] = None   # None while running and for a draw (nagari)
    is_ended: bool = False
    final_score: int = 0           # payout to the winner, set by the engine when the game ends

    def clone(self) -> "GameState":
        new_state = GameState()
        new_state.turn = self.turn
        new_state.phase = self.phase
        new_state.is_ended = self.is_ended
        new_state.winner = self.winner
        new_state.final_score = self.final_score
        new_state.deck = self.deck[:]
        new_state.floor = self.floor[:]
        new_state.ppeok_owners = self.ppeok_owners[:]
        new_state.players = [p.clone() for p in self.players]
        new_state.pending_hand_card = self.pending_hand_card
        return new_state

    def get_current_player(self) -> PlayerState:
        return self.players[self.turn]

    def get_player(self, idx: int) -> PlayerState:
        return self.players[idx]
