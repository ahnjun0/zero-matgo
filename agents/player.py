from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from core.card import card_label
from core.consts import (
    CardType, CardCode,
    ACTION_SELECT_LEFT, ACTION_SELECT_RIGHT, ACTION_GO, ACTION_STOP, ACTION_PASS,
)
from core.encoder import ObservationEncoder
from core.engine import MatgoEngine
from core.game_state import GameState, GamePhase
from core.rules import MatgoRules
from agents.evaluators import history_tail
from agents.mcts.search import MCTSSearcher


class BasePlayer(ABC):
    name = "player"

    def reset(self) -> None:
        """Called before every game."""

    @abstractmethod
    def act(self, state: GameState) -> int:
        """Choose an action for the player to move. Must only use that player's information."""


class RandomPlayer(BasePlayer):
    """Uniformly random legal action."""
    name = "random"

    def __init__(self, seed: Optional[int] = None):
        self.engine = MatgoEngine()
        self.rng = np.random.default_rng(seed)

    def act(self, state: GameState) -> int:
        actions = self.engine.legal_actions(state)
        return int(actions[self.rng.integers(len(actions))])


class RandomStopPlayer(RandomPlayer):
    """Random card play, but always stops as soon as it may."""
    name = "random-stop"

    def act(self, state: GameState) -> int:
        if state.phase == GamePhase.GO_STOP:
            return ACTION_STOP
        return super().act(state)


class HeuristicPlayer(BasePlayer):
    """Rule-based baseline: greedy one-step card valuation and a fixed go/stop rule.

    It captures whenever it can, values cards by type and by how close they bring
    either player to a scoring set, and stops when ahead by enough or under threat.
    """
    name = "heuristic"

    def act(self, state: GameState) -> int:
        if state.phase == GamePhase.PLAY_CARD:
            return self._choose_card_to_play(state)
        if state.phase == GamePhase.SELECT_FLOOR:
            return self._choose_floor_card(state)
        if state.phase == GamePhase.GO_STOP:
            return self._decide_go_stop(state)
        raise ValueError(f"No decision to make in phase {state.phase}")

    def _choose_card_to_play(self, state: GameState) -> int:
        hand = state.players[state.turn].hand
        real_cards = [c for c in hand if not c.is_dummy]
        if not real_cards:
            return ACTION_PASS

        best_action = -1
        max_score = -float('inf')
        for card in real_cards:
            score = 0.0
            matches = [c for c in state.floor if c.month == card.month]
            if matches:
                target = self._get_better_card(matches, state)
                score += self._evaluate_situation(state, target)
                score += self._evaluate_situation(state, card)
                score += 50.0  # capturing is almost always better than discarding
            else:
                # Discarding a valuable card is penalized by its value.
                score -= self._evaluate_situation(state, card)

            if score > max_score:
                max_score = score
                best_action = card.id
        return best_action

    def _choose_floor_card(self, state: GameState) -> int:
        played_card = state.pending_hand_card
        if not played_card:
            return ACTION_SELECT_LEFT
        matches = [c for c in state.floor if c.month == played_card.month]
        if len(matches) != 2:
            return ACTION_SELECT_LEFT

        # Same id order as the engine: action 48 takes the lower id, 49 the higher.
        matches.sort(key=lambda c: c.id)
        score0 = self._evaluate_situation(state, matches[0])
        score1 = self._evaluate_situation(state, matches[1])
        return ACTION_SELECT_LEFT if score0 >= score1 else ACTION_SELECT_RIGHT

    def _decide_go_stop(self, state: GameState) -> int:
        me = state.players[state.turn]
        op = state.players[1 - state.turn]
        if op.score >= 5:                       # the opponent is close to winning
            return ACTION_STOP
        if me.score >= 15 or me.go_count >= 3:  # enough already
            return ACTION_STOP
        return ACTION_GO

    def _evaluate_situation(self, state: GameState, card) -> float:
        score = 0.0
        me = state.players[state.turn]
        op = state.players[1 - state.turn]

        # Base value by card type.
        if card.type == CardType.KWANG:
            score += 50
            if card.code == CardCode.BI_KWANG:
                score -= 10
        elif card.code == CardCode.SSANG_PI or (card.month == 9 and card.type == CardType.YUL):
            score += 40
        elif card.code in [CardCode.GODORI, CardCode.HONG_DAN, CardCode.CHO_DAN, CardCode.CHUNG_DAN]:
            score += 30
        elif card.type in [CardType.YUL, CardType.TTI]:
            score += 20
        else:
            score += 5

        # Bonus for completing my own sets.
        if card.code == CardCode.GODORI:
            cnt = sum(1 for c in me.collected if c.code == CardCode.GODORI)
            if cnt == 2:
                score += 150
            elif cnt == 1:
                score += 30
        if card.type == CardType.TTI and card.code in [CardCode.HONG_DAN, CardCode.CHO_DAN, CardCode.CHUNG_DAN]:
            cnt = sum(1 for c in me.collected if c.code == card.code)
            if cnt == 2:
                score += 100
            elif cnt == 1:
                score += 20
        if card.type == CardType.KWANG:
            cnt = sum(1 for c in me.collected if c.type == CardType.KWANG)
            if cnt >= 2:
                score += 100

        # Bonus for denying a set the opponent is about to complete.
        if card.code == CardCode.GODORI:
            op_cnt = sum(1 for c in op.collected if c.code == CardCode.GODORI)
            if op_cnt == 2:
                score += 200
        if card.type == CardType.KWANG:
            op_cnt = sum(1 for c in op.collected if c.type == CardType.KWANG)
            if op_cnt >= 2:
                score += 150

        return score

    def _get_better_card(self, cards: List, state: GameState):
        best_c = cards[0]
        best_s = self._evaluate_situation(state, best_c)
        for c in cards[1:]:
            s = self._evaluate_situation(state, c)
            if s > best_s:
                best_s = s
                best_c = c
        return best_c


class MCTSPlayer(BasePlayer):
    """Plays the most visited action of a determinized MCTS.

    Keeps the observations it has seen in the current game, per seat, and passes
    them to the search as history for the root evaluation.
    """

    def __init__(self, searcher: MCTSSearcher, name: str = "mcts", max_history: int = 31):
        self.searcher = searcher
        self.name = name
        self.max_history = max_history
        self._history = {0: [], 1: []}
        self.last_result = None

    def reset(self) -> None:
        self._history = {0: [], 1: []}
        self.last_result = None

    def act(self, state: GameState) -> int:
        seat = state.turn
        past = self._history[seat]
        recent = history_tail(past, self.max_history + 1)
        history = np.stack(recent) if recent else None

        self.last_result = self.searcher.search(state, history=history, add_noise=False)
        past.append(ObservationEncoder.encode(state))
        return self.last_result.best_action()


class HumanPlayer(BasePlayer):
    """Terminal player. Shows only what the player to move is allowed to see."""
    name = "human"

    def __init__(self):
        self.engine = MatgoEngine()

    def act(self, state: GameState) -> int:
        self._print_status(state)
        actions = self._describe_actions(state)
        for i, (_, text) in enumerate(actions):
            print(f"  [{i}] {text}")
        while True:
            raw = input("> choose: ").strip()
            if raw.isdigit() and int(raw) < len(actions):
                return actions[int(raw)][0]
            print(f"  enter a number between 0 and {len(actions) - 1}")

    def _describe_actions(self, state: GameState):
        floor_months = {c.month for c in state.floor}
        if state.phase == GamePhase.PLAY_CARD:
            hand = sorted(state.players[state.turn].hand, key=lambda c: c.id)
            out, seen_pass = [], False
            for c in hand:
                if c.is_dummy:
                    if not seen_pass:
                        out.append((ACTION_PASS, "pass (flip from the deck only)"))
                        seen_pass = True
                else:
                    mark = "  <- matches the floor" if c.month in floor_months else ""
                    out.append((c.id, card_label(c) + mark))
            return out or [(ACTION_PASS, "pass (flip from the deck only)")]
        if state.phase == GamePhase.SELECT_FLOOR:
            month = state.pending_hand_card.month
            pair = sorted((c for c in state.floor if c.month == month), key=lambda c: c.id)
            return [(ACTION_SELECT_LEFT, f"take {card_label(pair[0])}"),
                    (ACTION_SELECT_RIGHT, f"take {card_label(pair[1])}")]
        return [(ACTION_GO, "go (keep playing for a higher payout)"),
                (ACTION_STOP, "stop (win now)")]

    def _print_status(self, state: GameState):
        me, op = state.players[state.turn], state.players[1 - state.turn]
        fmt = lambda cards: ", ".join(card_label(c) for c in sorted(cards, key=lambda c: c.id)) or "-"
        print("\n" + "=" * 72)
        print(f"Your turn (player {state.turn}) | phase: {state.phase.name} | deck: {len(state.deck)} cards")
        print(f"Opponent: {self._summary(op)} | cards in hand: {len(op.hand)}")
        print(f"  captured: {fmt(op.collected)}")
        print(f"You:      {self._summary(me)}")
        print(f"  captured: {fmt(me.collected)}")
        print(f"Floor: {fmt(state.floor)}")
        if state.phase == GamePhase.SELECT_FLOOR:
            print(f"You played {card_label(state.pending_hand_card)}; two floor cards match.")
        print("-" * 72)

    @staticmethod
    def _summary(player) -> str:
        r_yul, r_pi = MatgoRules.get_optimal_score_options(player.collected)
        res = r_pi if player.gukjin_is_pi else r_yul
        return (f"score {player.score}, go {player.go_count} | brights {res.kwang_cnt}, "
                f"animals {res.yul_cnt}, ribbons {res.tti_cnt}, junk {res.pi_cnt}")
