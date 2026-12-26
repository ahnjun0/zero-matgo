"""The observation must contain what the player sees and nothing else."""
import numpy as np

from core.card import DUMMY_CARD, FULL_DECK
from core.encoder import ObservationEncoder as Enc
from core.engine import MatgoEngine
from envs.matgo_env import MatgoEnv


def _mid_game_state(seed: int, moves: int = 9):
    env = MatgoEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(moves):
        if env.state.is_ended:
            break
        env.step(int(rng.choice(env.legal_actions())))
    return env.state


def test_channels_mark_the_right_cards():
    state = _mid_game_state(seed=1)
    if state.is_ended:
        return
    me, op = state.players[state.turn], state.players[1 - state.turn]
    obs = Enc.encode(state)

    def ids(channel):
        return set(np.nonzero(obs[channel])[0])

    assert ids(Enc.C_MY_HAND) == {c.id for c in me.hand if not c.is_dummy}
    assert ids(Enc.C_FLOOR) == {c.id for c in state.floor}
    assert ids(Enc.C_MY_COLLECTED) == {c.id for c in me.collected}
    assert ids(Enc.C_OP_COLLECTED) == {c.id for c in op.collected}
    assert not obs[Enc.C_OP_OPEN].any()

    # Static features: one month and one type per card.
    assert (obs[Enc.C_MONTH_START:Enc.C_MONTH_START + 12].sum(axis=0) == 1).all()
    assert (obs[Enc.C_TYPE_KWANG:Enc.C_TYPE_PI + 1].sum(axis=0) == 1).all()
    for card in FULL_DECK:
        assert obs[Enc.C_MONTH_START + card.month - 1, card.id] == 1


def test_observation_ignores_hidden_information():
    """Reshuffling the opponent's hand and the deck must not change the observation."""
    rng = np.random.default_rng(0)
    checked = 0
    for seed in range(40):
        state = _mid_game_state(seed)
        if state.is_ended:
            continue
        reference = Enc.encode(state)
        op = state.players[1 - state.turn]

        hidden = [c for c in op.hand if not c.is_dummy] + state.deck
        n_hand = sum(not c.is_dummy for c in op.hand)
        for _ in range(5):
            shuffled = [hidden[i] for i in rng.permutation(len(hidden))]
            alt = state.clone()
            alt.players[1 - state.turn].hand = shuffled[:n_hand] + [c for c in op.hand if c.is_dummy]
            alt.deck = shuffled[n_hand:]
            assert np.array_equal(Enc.encode(alt), reference)
        checked += 1
    assert checked >= 30


def test_opponent_hand_is_not_visible():
    state = _mid_game_state(seed=2)
    obs = Enc.encode(state)
    op_hand = [c.id for c in state.players[1 - state.turn].hand if not c.is_dummy]
    position_channels = [Enc.C_MY_HAND, Enc.C_FLOOR, Enc.C_MY_COLLECTED, Enc.C_OP_COLLECTED, Enc.C_OP_OPEN]
    assert not obs[position_channels][:, op_hand].any()


def test_player_argument_selects_the_point_of_view():
    state = _mid_game_state(seed=3)
    for player in (0, 1):
        obs = Enc.encode(state, player=player)
        hand = {c.id for c in state.players[player].hand if not c.is_dummy}
        assert set(np.nonzero(obs[Enc.C_MY_HAND])[0]) == hand
    assert np.array_equal(Enc.encode(state), Enc.encode(state, player=state.turn))


def test_pass_ticket_does_not_mark_a_card():
    """Pass tickets have id -1. The original encoder indexed with it and marked card 47."""
    state = _mid_game_state(seed=4, moves=0)
    me = state.players[state.turn]
    me.hand = [c for c in me.hand if c.id != 47] + [DUMMY_CARD]

    obs = Enc.encode(state)

    assert obs[Enc.C_MY_HAND, 47] == 0
    assert obs[Enc.C_MY_HAND].sum() == sum(not c.is_dummy for c in me.hand)


def test_select_floor_markers_match_the_engine():
    """Channels 11/12 mark the cards that actions 48/49 capture."""
    engine = MatgoEngine()
    found = 0
    for seed in range(200):
        env = MatgoEnv()
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while not env.state.is_ended:
            state = env.state
            if state.phase.name == "SELECT_FLOOR":
                obs = Enc.encode(state)
                left = int(np.argmax(obs[Enc.C_SELECT_LEFT]))
                right = int(np.argmax(obs[Enc.C_SELECT_RIGHT]))
                assert obs[Enc.C_SELECT_LEFT].sum() == 1 and obs[Enc.C_SELECT_RIGHT].sum() == 1
                assert left < right
                for action, expected in ((48, left), (49, right)):
                    trial = state.clone()
                    engine.process_action(trial, action)
                    everywhere = trial.players[state.turn].collected + trial.floor
                    assert any(c.id == expected for c in everywhere)
                    other = right if expected == left else left
                    # The card that was not chosen is not captured by the hand card.
                    assert (any(c.id == other for c in trial.floor)
                            or any(c.id == other for c in trial.players[state.turn].collected))
                found += 1
            env.step(int(rng.choice(env.legal_actions())))
        if found >= 20:
            break
    assert found >= 20
