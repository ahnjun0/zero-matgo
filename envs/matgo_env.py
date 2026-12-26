from typing import List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from core.card import FULL_DECK, card_label
from core.consts import NUM_ACTIONS, NUM_CARDS
from core.encoder import ObservationEncoder
from core.engine import MatgoEngine
from core.game_state import GameState, GamePhase


class MatgoEnv(gym.Env):
    """Two-player Matgo as a Gymnasium environment.

    The environment is turn-based and self-contained: ``step`` applies the action of
    the player to move (``env.state.turn``) and returns the observation of whoever
    moves next. All rules live in ``MatgoEngine``; this class deals the cards and
    converts states to observations.

    Observation: ``(32, 48)`` float array, see ``ObservationEncoder``.
    Action: ``Discrete(53)``. ``info["legal_actions"]`` lists the legal ones.
    Reward: payout of the player who just acted. It is non-zero only on the winning move.
    """
    metadata = {'render_modes': ['ansi']}

    def __init__(self, render_mode: Optional[str] = None):
        super().__init__()
        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(ObservationEncoder.TOTAL_CHANNELS, NUM_CARDS), dtype=np.float32,
        )
        self.render_mode = render_mode
        self.state: Optional[GameState] = None
        self.engine = MatgoEngine()

    def reset(self, seed=None, options=None):
        """Shuffle and deal: 8 cards to the floor, 10 to each hand, 20 to the deck.

        A deal that contains four cards of one month (chongtong) would end the game
        before the first move. Such deals carry no decision to learn from, so they
        are dealt again.
        """
        super().reset(seed=seed)

        while True:
            order = self.np_random.permutation(NUM_CARDS)
            deck = [FULL_DECK[i] for i in order]

            self.state = GameState()
            self.state.floor = deck[:8]
            self.state.players[0].hand = deck[8:18]
            self.state.players[1].hand = deck[18:28]
            self.state.deck = deck[28:]
            self.state.turn = int(self.np_random.integers(2))
            self.state.phase = GamePhase.PLAY_CARD

            if not self.engine.check_initial_chongtong(self.state):
                break

        return self._get_observation(), {"legal_actions": self.legal_actions()}

    def step(self, action: int):
        if self.state.is_ended:
            return self._get_observation(), 0, True, False, {"info": "Game Already Ended", "legal_actions": []}

        reward, done, info = self.engine.process_action(self.state, int(action))
        info["legal_actions"] = self.legal_actions()
        return self._get_observation(), reward, done, False, info

    def legal_actions(self) -> List[int]:
        return self.engine.legal_actions(self.state)

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        mask[self.legal_actions()] = True
        return mask

    def render(self) -> str:
        """Full state as text, including both hands. Meant for debugging."""
        s = self.state
        fmt = lambda cards: ", ".join(card_label(c) for c in sorted(cards, key=lambda c: c.id)) or "-"
        lines = [f"turn: player {s.turn} | phase: {s.phase.name} | deck: {len(s.deck)} cards"]
        lines.append(f"floor: {fmt(s.floor)}")
        for i, p in enumerate(s.players):
            lines.append(f"player {i}: score {p.score}, go {p.go_count}")
            lines.append(f"  hand: {fmt(p.hand)}")
            lines.append(f"  collected: {fmt(p.collected)}")
        return "\n".join(lines)

    def _get_observation(self) -> np.ndarray:
        return ObservationEncoder.encode(self.state)
