from typing import Any, Dict, List, Tuple

from .card import Card, DUMMY_CARD
from .consts import (
    CardType, CardCode,
    ACTION_SELECT_LEFT, ACTION_SELECT_RIGHT, ACTION_GO, ACTION_STOP, ACTION_PASS,
)
from .game_state import GameState, GamePhase
from .rules import MatgoRules, PI_BAK_THRESHOLD

StepResult = Tuple[int, bool, Dict[str, Any]]


class MatgoEngine:
    """State-transition logic for two-player Go-Stop (Matgo).

    The engine is stateless: every method takes the ``GameState`` to work on and
    mutates it in place. The Gymnasium environment, the MCTS and the tests all go
    through ``legal_actions`` and ``process_action``, so there is one implementation
    of the rules.
    """

    def __init__(self):
        self.rules = MatgoRules()

    # =================================================================
    # Public API
    # =================================================================
    def legal_actions(self, state: GameState) -> List[int]:
        """Actions the player to move may take. Empty once the game has ended."""
        if state.is_ended:
            return []
        if state.phase == GamePhase.PLAY_CARD:
            hand = state.players[state.turn].hand
            actions = [c.id for c in hand if not c.is_dummy]
            # A pass ticket may be spent at any time. With no real card left it is the only move.
            if not actions or any(c.is_dummy for c in hand):
                actions.append(ACTION_PASS)
            return actions
        if state.phase == GamePhase.SELECT_FLOOR:
            return [ACTION_SELECT_LEFT, ACTION_SELECT_RIGHT]
        if state.phase == GamePhase.GO_STOP:
            return [ACTION_GO, ACTION_STOP]
        return []

    def process_action(self, state: GameState, action: int) -> StepResult:
        """Apply ``action`` for the player to move.

        Returns ``(reward, is_ended, info)``. The reward is the payout of the player
        who just acted and is non-zero only on the move that wins the game.
        Raises ``ValueError`` for an action that is not legal in ``state``.
        """
        if state.is_ended:
            return 0, True, {"info": "Game Already Ended"}

        if state.phase == GamePhase.PLAY_CARD:
            return self._handle_play_card(state, action)
        if state.phase == GamePhase.SELECT_FLOOR:
            return self._handle_select_floor(state, action)
        if state.phase == GamePhase.GO_STOP:
            return self._handle_go_stop(state, action)
        raise ValueError(f"Invalid phase: {state.phase}")

    # =================================================================
    # Phase handlers
    # =================================================================
    def _handle_play_card(self, state: GameState, action: int) -> StepResult:
        player = state.players[state.turn]

        if action == ACTION_PASS:
            # With an empty hand the turn consists of the deck flip only.
            if not player.hand:
                return self._resolve_mechanics(state, hand_card=None, selected_floor=None)
            dummy = next((c for c in player.hand if c.is_dummy), None)
            if dummy is None:
                raise ValueError("Illegal action: pass without a pass ticket")
            player.hand.remove(dummy)
            return self._resolve_mechanics(state, hand_card=None, selected_floor=None)

        card = next((c for c in player.hand if c.id == action and not c.is_dummy), None)
        if card is None:
            raise ValueError(f"Illegal action {action}: card is not in the hand of player {state.turn}")

        hand_matches = [c for c in player.hand if c.month == card.month and c.id != card.id]
        floor_matches = [c for c in state.floor if c.month == card.month]

        # Bomb: three of a month in hand and the fourth on the floor.
        is_bomb = len(hand_matches) == 2 and len(floor_matches) == 1
        # House rule: two in hand and two on the floor are also taken at once.
        is_2_2_bomb = len(hand_matches) == 1 and len(floor_matches) == 2

        if is_bomb or is_2_2_bomb:
            player.hand.remove(card)
            for c in hand_matches:
                player.hand.remove(c)
            for c in floor_matches:
                state.floor.remove(c)
            player.collected.extend([card] + hand_matches + floor_matches)
            self._steal_pi(state, 1)

            # One pass ticket per extra card that left the hand.
            player.hand.append(DUMMY_CARD)
            if is_bomb:
                player.hand.append(DUMMY_CARD)
                player.bomb_count += 1
                player.shake_count += 1  # a bomb doubles the payout like a shake

            # The hand cards are already captured, so only the deck flip remains.
            return self._resolve_mechanics(state, hand_card=None, selected_floor=None)

        player.hand.remove(card)

        if len(floor_matches) == 2:
            state.pending_hand_card = card
            state.phase = GamePhase.SELECT_FLOOR
            return 0, False, {"info": "Select Floor"}

        return self._resolve_mechanics(state, card, None)

    def _handle_select_floor(self, state: GameState, action: int) -> StepResult:
        if action not in (ACTION_SELECT_LEFT, ACTION_SELECT_RIGHT):
            raise ValueError(f"Illegal action {action} in SELECT_FLOOR")

        card = state.pending_hand_card
        matched = [c for c in state.floor if c.month == card.month]
        if len(matched) != 2:
            raise RuntimeError("SELECT_FLOOR requires exactly two matching floor cards")

        # Sorted by id so that actions 48/49 mean the same cards as the encoder's
        # SELECT_LEFT / SELECT_RIGHT channels.
        matched.sort(key=lambda c: c.id)
        selected = matched[0] if action == ACTION_SELECT_LEFT else matched[1]

        state.pending_hand_card = None
        state.phase = GamePhase.PLAY_CARD
        return self._resolve_mechanics(state, card, selected)

    def _handle_go_stop(self, state: GameState, action: int) -> StepResult:
        p_idx = state.turn
        player = state.players[p_idx]
        opponent = state.players[1 - p_idx]

        if action == ACTION_GO:
            player.go_count += 1
            player.last_go_score = player.score

            # Going with no cards left to play can never raise the score: draw (nagari).
            if not opponent.hand:
                state.winner = None
                state.is_ended = True
                state.phase = GamePhase.GAME_OVER
                return 0, True, {"info": "Nagari (GO but No Hand - No extra score)"}

            state.turn = 1 - p_idx
            state.phase = GamePhase.PLAY_CARD
            return 0, False, {"info": f"GO! ({player.go_count})"}

        if action == ACTION_STOP:
            # On stop the gukjin is counted whichever way scores more.
            if not player.gukjin_is_pi:
                r_yul, r_pi = self.rules.get_optimal_score_options(player.collected)
                if r_pi.score > r_yul.score:
                    player.gukjin_is_pi = True
                    player.score = r_pi.score

            score = self._calculate_final_score(player, opponent)
            return self._end_game(state, p_idx, score, "STOP (Win)")

        raise ValueError(f"Illegal action {action} in GO_STOP")

    # =================================================================
    # Turn resolution: hand card -> deck flip -> capture -> score
    # =================================================================
    def _resolve_mechanics(self, state: GameState, hand_card, selected_floor) -> StepResult:
        player = state.players[state.turn]
        taken: List[Card] = []

        # 1. Hand card against the floor.
        hand_card_on_floor = False
        if hand_card:
            floor_matches = [c for c in state.floor if c.month == hand_card.month]
            if not floor_matches:
                state.floor.append(hand_card)
                hand_card_on_floor = True
            elif len(floor_matches) == 1:
                target = floor_matches[0]
                taken.extend([hand_card, target])
                state.floor.remove(target)
            elif len(floor_matches) == 2:
                target = selected_floor if selected_floor else floor_matches[0]
                taken.extend([hand_card, target])
                state.floor.remove(target)
            else:
                # Three on the floor is a ppeok stack; the fourth card takes all of it.
                taken.append(hand_card)
                taken.extend(floor_matches)
                for c in floor_matches:
                    state.floor.remove(c)
                self._steal_pi(state, self._ppeok_capture_bonus(state, hand_card.month))

        # 2. Deck flip.
        if state.deck:
            deck_card = state.deck.pop()
            month = deck_card.month
            deck_matches = [c for c in state.floor if c.month == month]
            # The hand card and the card it just captured, if they share the flipped month.
            captured_pair = [c for c in taken if c.month == month]

            if len(captured_pair) == 2 and len(deck_matches) == 1:
                # Ttadak: two were on the floor, the hand card took one and the flip
                # is the fourth. All four are captured and the opponent pays one junk.
                last = deck_matches[0]
                state.floor.remove(last)
                taken.extend([deck_card, last])
                self._steal_pi(state, 1)

            elif len(captured_pair) == 2:
                # Ppeok: the flip matches the pair just captured. All three stay on
                # the floor as a stack and the turn captures nothing of that month.
                state.floor.extend(captured_pair)
                state.floor.append(deck_card)
                taken = [c for c in taken if c.month != month]
                state.ppeok_owners[month] = state.turn

                player.ppeok_count += 1
                if player.ppeok_count >= 3:
                    player.score = 7
                    return self._end_game(state, state.turn, 7, "Three Ppeok Win")

            elif not deck_matches:
                state.floor.append(deck_card)

            elif hand_card_on_floor and month == hand_card.month:
                # Jjok: the hand card found no match and the flip pairs with it.
                # Both are captured and the opponent pays one junk.
                state.floor.remove(hand_card)
                taken.extend([hand_card, deck_card])
                self._steal_pi(state, 1)

            elif len(deck_matches) == 3:
                taken.append(deck_card)
                taken.extend(deck_matches)
                for c in deck_matches:
                    state.floor.remove(c)
                self._steal_pi(state, self._ppeok_capture_bonus(state, month))

            else:
                # One or two matches. With two, the card that reached the floor first
                # is taken; unlike for a hand card, no choice is offered.
                target = deck_matches[0]
                state.floor.remove(target)
                taken.extend([deck_card, target])

        # 3. Capture. Clearing the floor (sweep) costs the opponent one junk.
        player.collected.extend(taken)
        if not state.floor and taken:
            self._steal_pi(state, 1)

        # 4. Score.
        self._update_score(player)

        # 5. Go/stop decision.
        if self._can_go_stop(player):
            state.phase = GamePhase.GO_STOP
            return 0, False, {"info": "Decide Go/Stop"}

        # 6. Both hands empty and nobody stopped: draw (nagari), whatever the scores.
        if not state.players[0].hand and not state.players[1].hand:
            state.is_ended = True
            state.winner = None
            state.phase = GamePhase.GAME_OVER
            return 0, True, {"info": "Nagari (Exhaustion without Stop)"}

        state.turn = 1 - state.turn
        state.phase = GamePhase.PLAY_CARD
        return 0, False, {}

    # =================================================================
    # Helpers
    # =================================================================
    def _end_game(self, state: GameState, winner: int, score: int, info: str) -> StepResult:
        state.winner = winner
        state.is_ended = True
        state.phase = GamePhase.GAME_OVER
        state.final_score = score
        return score, True, {"info": info}

    def _ppeok_capture_bonus(self, state: GameState, month: int) -> int:
        """Junk cards owed for capturing a ppeok stack: two if the capturer made it."""
        owner = state.ppeok_owners[month]
        state.ppeok_owners[month] = -1
        return 2 if owner == state.turn else 1

    def _steal_pi(self, state: GameState, count: int) -> None:
        """Move up to ``count`` junk cards from the opponent to the player to move."""
        op = state.players[1 - state.turn]
        me = state.players[state.turn]
        pis = [c for c in op.collected if c.type == CardType.PI]

        for _ in range(count):
            if not pis:
                break
            # Plain junk goes first; a double junk is handed over only when nothing else is left.
            target = next((c for c in pis if c.code != CardCode.SSANG_PI), None)
            if target is None:
                target = pis[-1]
            op.collected.remove(target)
            me.collected.append(target)
            pis.remove(target)

    def _update_score(self, player) -> None:
        r_yul, r_pi = self.rules.get_optimal_score_options(player.collected)

        if player.gukjin_is_pi:
            player.score = r_pi.score
        elif r_yul.score >= 7:
            player.score = r_yul.score
        elif r_pi.score >= 7:
            # Convert the gukjin only when that is what brings the score to 7.
            player.gukjin_is_pi = True
            player.score = r_pi.score
        else:
            player.score = r_yul.score

    def _can_go_stop(self, player) -> bool:
        if player.score < 7:
            return False
        if player.go_count == 0:
            return True
        return player.score > player.last_go_score

    def _calculate_final_score(self, winner, loser) -> int:
        """Payout of a stop: the winner's score with the go, shake and bak multipliers."""
        w_y, w_p = self.rules.get_optimal_score_options(winner.collected)
        if winner.gukjin_is_pi:
            winner_res = w_p
        else:
            winner_res = w_y if w_y.score >= w_p.score else w_p

        # The loser converts the gukjin only if that escapes the pi-bak penalty.
        l_y, l_p = self.rules.get_optimal_score_options(loser.collected)
        loser_res = l_y
        if loser.gukjin_is_pi:
            loser_res = l_p
        elif winner_res.pi_cnt >= 10:
            is_pibak_yul = l_y.pi_cnt <= PI_BAK_THRESHOLD
            is_pibak_pi = l_p.pi_cnt <= PI_BAK_THRESHOLD
            if is_pibak_yul and not is_pibak_pi:
                loser_res = l_p

        status = {
            'go_count': winner.go_count,
            'shake_count': winner.shake_count,
            'bomb_count': winner.bomb_count,
            'loser_go_count': loser.go_count,
        }
        return self.rules.calculate_final_payout(winner_res, loser_res, status)

    def check_initial_chongtong(self, state: GameState) -> bool:
        """Detect four cards of one month in the opening deal (chongtong).

        Four on the floor wins for the player to move, four in a hand wins for its
        owner, both for 10 points. Returns True if the game ended. ``MatgoEnv.reset``
        uses this to re-deal instead, see the README.
        """
        floor_counts: Dict[int, int] = {}
        for card in state.floor:
            floor_counts[card.month] = floor_counts.get(card.month, 0) + 1

        if any(count == 4 for count in floor_counts.values()):
            state.players[state.turn].score = 10
            self._end_game(state, state.turn, 10, "Chongtong (floor)")
            return True

        for p_idx in (0, 1):
            month_counts: Dict[int, int] = {}
            for card in state.players[p_idx].hand:
                month_counts[card.month] = month_counts.get(card.month, 0) + 1
            if any(count == 4 for count in month_counts.values()):
                state.players[p_idx].score = 10
                self._end_game(state, p_idx, 10, "Chongtong (hand)")
                return True

        return False
