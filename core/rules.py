from dataclasses import dataclass
from typing import Dict, List, Tuple

from .card import Card
from .consts import CardType, CardCode

# House-rule thresholds.
PI_BAK_THRESHOLD = 7    # pi-bak applies when the loser holds this many junk or fewer
MUNG_BAK_THRESHOLD = 7  # mung-bak applies when the winner holds this many animals or more


@dataclass
class ScoreResult:
    score: int = 0

    kwang_cnt: int = 0
    yul_cnt: int = 0
    pi_cnt: int = 0         # a double junk counts as two
    tti_cnt: int = 0

    is_godori: bool = False
    is_hongdan: bool = False
    is_chodan: bool = False
    is_chungdan: bool = False

    gukjin_used_as: str = 'none'  # 'yul', 'pi', or 'none' when the gukjin was not collected


class MatgoRules:
    """Scoring and payout rules. Pure functions of the collected cards."""

    @staticmethod
    def calculate_score(cards: List[Card], gukjin_as_pi: bool = False) -> ScoreResult:
        """Score a pile of collected cards.

        ``gukjin_as_pi`` counts the September animal card as a double junk instead.
        """
        result = ScoreResult()

        kwang_list, yul_list, tti_list, pi_list, has_gukjin = MatgoRules._classify_cards(cards, gukjin_as_pi)
        if has_gukjin:
            result.gukjin_used_as = 'pi' if gukjin_as_pi else 'yul'

        result.kwang_cnt = len(kwang_list)
        result.score += MatgoRules._calc_kwang_score(kwang_list)

        y_score, y_cnt, is_godori = MatgoRules._calc_yul_score(yul_list)
        result.score += y_score
        result.yul_cnt = y_cnt
        result.is_godori = is_godori

        t_score, t_cnt, (is_hong, is_cho, is_chung) = MatgoRules._calc_tti_score(tti_list)
        result.score += t_score
        result.tti_cnt = t_cnt
        result.is_hongdan = is_hong
        result.is_chodan = is_cho
        result.is_chungdan = is_chung

        p_score, p_cnt = MatgoRules._calc_pi_score(pi_list)
        result.score += p_score
        result.pi_cnt = p_cnt

        return result

    @staticmethod
    def get_optimal_score_options(cards: List[Card]) -> Tuple[ScoreResult, ScoreResult]:
        """Return ``(gukjin as animal, gukjin as double junk)``.

        Both entries are the same object when the gukjin was not collected.
        """
        has_gukjin = any(c.month == 9 and c.type == CardType.YUL for c in cards)

        res_yul = MatgoRules.calculate_score(cards, gukjin_as_pi=False)
        if not has_gukjin:
            return res_yul, res_yul

        res_pi = MatgoRules.calculate_score(cards, gukjin_as_pi=True)
        return res_yul, res_pi

    @staticmethod
    def calculate_final_payout(winner_res: ScoreResult, loser_res: ScoreResult, game_state: Dict) -> int:
        """Winner's payout after the go, shake and bak multipliers.

        ``game_state`` holds ``go_count``, ``shake_count`` and ``loser_go_count``.
        """
        final_score = winner_res.score

        # Go: +1 for the first, +2 in total from the second, then doubled for every go from the third.
        go_cnt = game_state.get('go_count', 0)
        if go_cnt > 0:
            final_score += min(go_cnt, 2)
            if go_cnt >= 3:
                final_score *= (2 ** (go_cnt - 2))

        # Shake: doubled per count. The engine raises shake_count for a bomb,
        # so bomb_count is not applied a second time here.
        shake_cnt = game_state.get('shake_count', 0)
        if shake_cnt > 0:
            final_score *= (2 ** shake_cnt)

        # Gwang-bak: the winner scored with brights and the loser has none.
        if winner_res.kwang_cnt >= 3 and loser_res.kwang_cnt == 0:
            final_score *= 2

        # Pi-bak: the winner scored with junk and the loser has few.
        if winner_res.pi_cnt >= 10 and loser_res.pi_cnt <= PI_BAK_THRESHOLD:
            final_score *= 2

        # Mung-bak: the winner holds many animals, whatever the loser holds.
        if winner_res.yul_cnt >= MUNG_BAK_THRESHOLD:
            final_score *= 2

        # Go-bak: the loser called go earlier and still lost.
        if game_state.get('loser_go_count', 0) > 0:
            final_score *= 2

        return int(final_score)

    # =========================================================
    # Internal helpers
    # =========================================================
    @staticmethod
    def _classify_cards(cards: List[Card], gukjin_as_pi: bool):
        kwang, yul, tti, pi = [], [], [], []
        has_gukjin = False

        for card in cards:
            if card.month == 9 and card.type == CardType.YUL:
                has_gukjin = True
                (pi if gukjin_as_pi else yul).append(card)
                continue

            if card.type == CardType.KWANG:
                kwang.append(card)
            elif card.type == CardType.YUL:
                yul.append(card)
            elif card.type == CardType.TTI:
                tti.append(card)
            elif card.type == CardType.PI:
                pi.append(card)

        return kwang, yul, tti, pi, has_gukjin

    @staticmethod
    def _calc_kwang_score(cards: List[Card]) -> int:
        count = len(cards)
        if count == 5:
            return 15
        if count == 4:
            return 4
        if count == 3:
            has_bi = any(c.code == CardCode.BI_KWANG for c in cards)
            return 2 if has_bi else 3
        return 0

    @staticmethod
    def _calc_yul_score(cards: List[Card]) -> Tuple[int, int, bool]:
        count = len(cards)
        score = 0

        # House rule: seven animals score 1, each further one +1.
        # (The common rule starts at five; this follows the original implementation.)
        if count >= 7:
            score += (count - 6)

        godori_cnt = sum(1 for c in cards if c.code == CardCode.GODORI)
        is_godori = (godori_cnt == 3)
        if is_godori:
            score += 5

        return score, count, is_godori

    @staticmethod
    def _calc_tti_score(cards: List[Card]) -> Tuple[int, int, Tuple[bool, bool, bool]]:
        count = len(cards)
        score = 0

        # Five ribbons score 1, each further one +1.
        if count >= 5:
            score += (count - 4)

        hong = sum(1 for c in cards if c.code == CardCode.HONG_DAN)
        cho = sum(1 for c in cards if c.code == CardCode.CHO_DAN)
        chung = sum(1 for c in cards if c.code == CardCode.CHUNG_DAN)

        is_hong = (hong == 3)
        is_cho = (cho == 3)
        is_chung = (chung == 3)

        if is_hong:
            score += 3
        if is_cho:
            score += 3
        if is_chung:
            score += 3

        return score, count, (is_hong, is_cho, is_chung)

    @staticmethod
    def _calc_pi_score(cards: List[Card]) -> Tuple[int, int]:
        pi_count = 0
        for c in cards:
            if c.code == CardCode.SSANG_PI:
                pi_count += 2
            elif c.month == 9 and c.type == CardType.YUL:
                # The gukjin only reaches this list when it is counted as a double junk.
                pi_count += 2
            else:
                pi_count += 1

        # Ten junk score 1, each further one +1.
        score = 0
        if pi_count >= 10:
            score += (pi_count - 9)

        return score, pi_count
