from core.rules import MatgoRules, ScoreResult


def _base_state(**overrides):
    state = {
        "go_count": 0,
        "shake_count": 0,
        "bomb_count": 0,
        "loser_go_count": 0,
    }
    state.update(overrides)
    return state


def test_go_bonus_applies_linear_points():
    winner = ScoreResult(score=7)
    loser = ScoreResult(score=0)
    payout = MatgoRules.calculate_final_payout(winner, loser, _base_state(go_count=1))
    assert payout == 8


def test_triple_go_scales_exponentially():
    winner = ScoreResult(score=7)
    loser = ScoreResult(score=0)
    payout = MatgoRules.calculate_final_payout(winner, loser, _base_state(go_count=3))
    assert payout == (7 + 2) * 2  # +2점 후 2배


def test_dokbak_doubles_when_go_player_loses():
    winner = ScoreResult(score=7)
    loser = ScoreResult(score=0)
    payout = MatgoRules.calculate_final_payout(
        winner,
        loser,
        _base_state(go_count=0, loser_go_count=1),
    )
    assert payout == 14
