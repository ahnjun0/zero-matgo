"""State transitions of the engine: captures, special events, legality, invariants."""
import numpy as np
import pytest

from core.card import DUMMY_CARD, FULL_DECK
from core.consts import CardType
from core.engine import MatgoEngine
from core.game_state import GameState, GamePhase
from envs.matgo_env import MatgoEnv

engine = MatgoEngine()


def card(month, type_, nth=0):
    """The nth card of the given month and type."""
    return [c for c in FULL_DECK if c.month == month and c.type == type_][nth]


def month_cards(month):
    return [c for c in FULL_DECK if c.month == month]


def fresh_state(turn=0) -> GameState:
    state = GameState()
    state.turn = turn
    # Keep the opponent's hand non-empty so the game does not end on exhaustion.
    state.players[1 - turn].hand = [card(12, CardType.KWANG)]
    return state


# ---------------------------------------------------------------------
# Captures and special events
# ---------------------------------------------------------------------
def test_plain_capture_takes_hand_and_floor_card():
    state = fresh_state()
    jan = month_cards(1)
    state.players[0].hand = [jan[0]]
    state.floor = [jan[1], card(5, CardType.PI)]
    state.deck = [card(7, CardType.PI)]  # flips to no match

    engine.process_action(state, jan[0].id)

    assert set(state.players[0].collected) == {jan[0], jan[1]}
    assert card(7, CardType.PI) in state.floor
    assert state.turn == 1


def test_unmatched_card_goes_to_floor():
    state = fresh_state()
    played = card(1, CardType.PI)
    state.players[0].hand = [played]
    state.floor = [card(5, CardType.PI)]
    state.deck = [card(7, CardType.PI)]

    engine.process_action(state, played.id)

    assert played in state.floor
    assert state.players[0].collected == []


def test_jjok_captures_pair_and_steals_one_junk():
    """Hand card finds no match, the deck flip pairs with it: capture both, steal a junk."""
    state = fresh_state()
    jan = month_cards(1)
    state.players[0].hand = [jan[0]]
    state.floor = [card(5, CardType.PI)]
    state.deck = [jan[1]]
    victim_junk = card(3, CardType.PI)
    state.players[1].collected = [victim_junk]

    engine.process_action(state, jan[0].id)

    assert {jan[0], jan[1], victim_junk} == set(state.players[0].collected)
    assert state.players[1].collected == []


def test_ttadak_captures_all_four_and_steals_one_junk():
    """Two on the floor, hand card takes one, the flip is the fourth card of the month.

    The original code handled this as a ppeok and left four same-month cards on the
    floor, where nothing could ever capture them.
    """
    state = fresh_state()
    jan = month_cards(1)
    state.players[0].hand = [jan[0]]
    state.floor = [jan[1], jan[2], card(5, CardType.PI)]
    state.deck = [jan[3]]
    victim_junk = card(3, CardType.PI)
    state.players[1].collected = [victim_junk]

    _, done, _ = engine.process_action(state, jan[0].id)
    assert state.phase == GamePhase.SELECT_FLOOR and not done
    engine.process_action(state, 48)

    assert set(jan) <= set(state.players[0].collected)
    assert victim_junk in state.players[0].collected
    assert not any(c.month == 1 for c in state.floor)
    assert state.players[0].ppeok_count == 0
    assert state.ppeok_owners[1] == -1


def test_select_floor_actions_follow_card_id_order():
    """Action 48 takes the lower id and 49 the higher id, whatever the floor order is."""
    for action, expected_idx in ((48, 0), (49, 1)):
        state = fresh_state()
        jan = month_cards(1)
        state.players[0].hand = [jan[3]]
        state.floor = [jan[2], jan[0]]           # deliberately not sorted
        state.deck = [card(7, CardType.PI)]

        engine.process_action(state, jan[3].id)
        engine.process_action(state, action)

        expected = sorted([jan[0], jan[2]], key=lambda c: c.id)[expected_idx]
        assert expected in state.players[0].collected
        assert len([c for c in state.floor if c.month == 1]) == 1


def test_sweep_steals_one_junk():
    state = fresh_state()
    jan = month_cards(1)
    feb = month_cards(2)
    state.players[0].hand = [jan[0]]
    state.floor = [jan[1], feb[0]]
    state.deck = [feb[1]]            # the flip captures the last floor card
    victim_junk = card(3, CardType.PI)
    state.players[1].collected = [victim_junk]

    engine.process_action(state, jan[0].id)

    assert state.floor == []
    assert victim_junk in state.players[0].collected


def test_two_two_bomb_takes_four_and_grants_one_pass_ticket():
    state = fresh_state()
    jan = month_cards(1)
    state.players[0].hand = [jan[0], jan[1], card(5, CardType.PI)]
    state.floor = [jan[2], jan[3]]
    state.deck = [card(7, CardType.PI)]

    engine.process_action(state, jan[0].id)

    assert set(jan) <= set(state.players[0].collected)
    assert sum(c.is_dummy for c in state.players[0].hand) == 1
    assert state.players[0].bomb_count == 0 and state.players[0].shake_count == 0


def test_steal_prefers_plain_junk_over_double_junk():
    state = fresh_state()
    double = next(c for c in FULL_DECK if c.is_ssang_pi)
    plain = card(3, CardType.PI)
    state.players[1].collected = [double, plain]

    engine._steal_pi(state, 1)

    assert state.players[0].collected == [plain]
    assert state.players[1].collected == [double]


def test_stop_records_payout_and_winner():
    state = fresh_state()
    p0 = state.players[0]
    p0.collected = [c for c in FULL_DECK if c.type == CardType.KWANG]  # five brights: 15 points
    p0.score = 15
    state.players[1].collected = [card(1, CardType.PI)]
    state.phase = GamePhase.GO_STOP

    reward, done, _ = engine.process_action(state, 51)

    assert done and state.is_ended and state.winner == 0
    assert reward == state.final_score == 30  # 15 points doubled by gwang-bak
    assert engine.legal_actions(state) == []


# ---------------------------------------------------------------------
# Legality
# ---------------------------------------------------------------------
def test_legal_actions_by_phase():
    state = fresh_state()
    state.players[0].hand = [card(1, CardType.PI), card(2, CardType.PI)]
    assert sorted(engine.legal_actions(state)) == sorted(c.id for c in state.players[0].hand)

    state.players[0].hand.append(DUMMY_CARD)
    assert 52 in engine.legal_actions(state)

    state.phase = GamePhase.SELECT_FLOOR
    assert engine.legal_actions(state) == [48, 49]
    state.phase = GamePhase.GO_STOP
    assert engine.legal_actions(state) == [50, 51]


@pytest.mark.parametrize("phase,action", [
    (GamePhase.PLAY_CARD, 47),   # a card that is not in the hand
    (GamePhase.PLAY_CARD, 50),   # go outside the go/stop phase
    (GamePhase.GO_STOP, 0),
    (GamePhase.SELECT_FLOOR, 51),
])
def test_illegal_actions_raise(phase, action):
    state = fresh_state()
    state.players[0].hand = [card(1, CardType.PI)]
    state.phase = phase
    if phase == GamePhase.SELECT_FLOOR:
        state.pending_hand_card = card(2, CardType.PI)
    with pytest.raises(ValueError):
        engine.process_action(state, action)


# ---------------------------------------------------------------------
# Cloning
# ---------------------------------------------------------------------
def test_clone_is_independent_of_the_original():
    env = MatgoEnv()
    env.reset(seed=3)
    original = env.state
    snapshot = _snapshot(original)

    copy = original.clone()
    rng = np.random.default_rng(0)
    while not copy.is_ended:
        actions = engine.legal_actions(copy)
        engine.process_action(copy, int(rng.choice(actions)))

    assert _snapshot(original) == snapshot, "playing on a clone must not change the source state"
    assert _snapshot(original.clone()) == snapshot


def _snapshot(state: GameState):
    return (
        state.turn, int(state.phase), state.is_ended, state.winner, state.final_score,
        [c.id for c in state.floor], [c.id for c in state.deck], tuple(state.ppeok_owners),
        None if state.pending_hand_card is None else state.pending_hand_card.id,
        tuple((tuple(c.id for c in p.hand), tuple(c.id for c in p.collected), p.score, p.go_count,
               p.last_go_score, p.shake_count, p.bomb_count, p.ppeok_count, p.gukjin_is_pi)
              for p in state.players),
    )


# ---------------------------------------------------------------------
# Whole-game invariants under random play
# ---------------------------------------------------------------------
def _all_real_cards(state: GameState):
    cards = list(state.floor) + list(state.deck)
    for p in state.players:
        cards += [c for c in p.hand if not c.is_dummy] + list(p.collected)
    if state.pending_hand_card is not None:
        cards.append(state.pending_hand_card)
    return cards


@pytest.mark.parametrize("seed", range(300))
def test_random_games_keep_invariants(seed):
    env = MatgoEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    state = env.state
    steps = 0

    while not state.is_ended:
        actions = engine.legal_actions(state)
        assert actions, "a running game always has a legal action"
        mover = state.turn
        _, reward, done, _, info = env.step(int(rng.choice(actions)))
        steps += 1
        assert steps < 200, "game does not terminate"

        # Every card is in exactly one place.
        ids = sorted(c.id for c in _all_real_cards(state))
        assert ids == list(range(48))

        # No month may sit on the floor with all four cards: nothing could capture it.
        for month in range(1, 13):
            assert sum(c.month == month for c in state.floor) <= 3

        # Hands stay balanced, pass tickets included.
        assert abs(len(state.players[0].hand) - len(state.players[1].hand)) <= 1

        if done:
            assert state.is_ended
            if state.winner is None:
                assert reward == 0 and state.final_score == 0
            else:
                assert state.winner == mover, "only the player who just moved can win"
                assert reward == state.final_score > 0

    assert state.phase == GamePhase.GAME_OVER


# ---------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------
def test_env_reset_is_deterministic_for_a_seed():
    a, b = MatgoEnv(), MatgoEnv()
    obs_a, info_a = a.reset(seed=123)
    obs_b, info_b = b.reset(seed=123)

    assert np.array_equal(obs_a, obs_b)
    assert _snapshot(a.state) == _snapshot(b.state)
    assert info_a["legal_actions"] == info_b["legal_actions"]

    c = MatgoEnv()
    c.reset(seed=124)
    assert _snapshot(a.state) != _snapshot(c.state)


def test_env_deal_and_spaces():
    env = MatgoEnv()
    for seed in range(200):
        obs, info = env.reset(seed=seed)
        s = env.state
        assert (len(s.floor), len(s.players[0].hand), len(s.players[1].hand), len(s.deck)) == (8, 10, 10, 20)
        assert not s.is_ended, "chongtong deals are dealt again"
        for cards in (s.floor, s.players[0].hand, s.players[1].hand):
            for month in range(1, 13):
                assert sum(c.month == month for c in cards) < 4
        assert env.observation_space.contains(obs)
        assert all(env.action_space.contains(a) for a in info["legal_actions"])
        assert env.action_mask().sum() == len(info["legal_actions"])


def test_env_rejects_illegal_action():
    env = MatgoEnv()
    env.reset(seed=0)
    illegal = next(a for a in range(48) if a not in env.legal_actions())
    with pytest.raises(ValueError):
        env.step(illegal)
