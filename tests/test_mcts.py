"""Determinization and tree search."""
import numpy as np
import pytest

from core.card import DUMMY_CARD, FULL_DECK
from core.consts import CardType
from core.engine import MatgoEngine
from core.game_state import GameState, GamePhase
from envs.matgo_env import MatgoEnv
from agents.arena import play_match
from agents.evaluators import ScoreDiffEvaluator, UniformEvaluator
from agents.mcts.node import MCTSNode
from agents.mcts.search import MCTSSearcher, determinize, outcome_value
from agents.player import MCTSPlayer, RandomPlayer

engine = MatgoEngine()


def card(month, type_, nth=0):
    return [c for c in FULL_DECK if c.month == month and c.type == type_][nth]


def _mid_game_state(seed: int, moves: int = 8) -> GameState:
    env = MatgoEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(moves):
        if env.state.is_ended:
            break
        env.step(int(rng.choice(env.legal_actions())))
    return env.state


def _real_ids(cards):
    return sorted(c.id for c in cards if not c.is_dummy)


# ---------------------------------------------------------------------
# Determinization
# ---------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(30))
def test_determinization_keeps_everything_the_player_knows(seed):
    state = _mid_game_state(seed)
    if state.is_ended:
        return
    rng = np.random.default_rng(seed)
    me, op = state.turn, 1 - state.turn

    for _ in range(10):
        world = determinize(state, rng)

        assert world.turn == state.turn and world.phase == state.phase
        assert [c.id for c in world.players[me].hand] == [c.id for c in state.players[me].hand]
        assert [c.id for c in world.floor] == [c.id for c in state.floor]
        for p in (0, 1):
            assert [c.id for c in world.players[p].collected] == [c.id for c in state.players[p].collected]
            assert world.players[p].score == state.players[p].score

        # The opponent keeps the number of real cards and of pass tickets.
        assert len(world.players[op].hand) == len(state.players[op].hand)
        assert (sum(c.is_dummy for c in world.players[op].hand)
                == sum(c.is_dummy for c in state.players[op].hand))
        assert len(world.deck) == len(state.deck)

        # The hidden cards are a permutation of the truly hidden cards.
        hidden_true = _real_ids(state.players[op].hand) + _real_ids(state.deck)
        hidden_world = _real_ids(world.players[op].hand) + _real_ids(world.deck)
        assert sorted(hidden_true) == sorted(hidden_world)


def test_determinization_does_not_touch_the_root_state():
    state = _mid_game_state(seed=5)
    before = ([c.id for c in state.players[0].hand], [c.id for c in state.players[1].hand],
              [c.id for c in state.deck])
    rng = np.random.default_rng(0)
    for _ in range(20):
        determinize(state, rng)
    assert before == ([c.id for c in state.players[0].hand], [c.id for c in state.players[1].hand],
                      [c.id for c in state.deck])


def test_determinization_actually_varies_the_hidden_cards():
    state = _mid_game_state(seed=6)
    rng = np.random.default_rng(0)
    op = 1 - state.turn
    hands = {tuple(_real_ids(determinize(state, rng).players[op].hand)) for _ in range(50)}
    assert len(hands) > 40


def test_determinization_never_duplicates_the_pending_card():
    """In SELECT_FLOOR the played card is in neither hand nor floor; it is still known.

    The original code treated it as hidden and could deal a second copy to the
    opponent or the deck.
    """
    found = 0
    for seed in range(300):
        env = MatgoEnv()
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        while not env.state.is_ended and env.state.phase != GamePhase.SELECT_FLOOR:
            env.step(int(rng.choice(env.legal_actions())))
        state = env.state
        if state.is_ended:
            continue
        pending = state.pending_hand_card
        for _ in range(5):
            world = determinize(state, rng)
            everything = world.floor + world.deck + world.players[0].hand + world.players[1].hand \
                + world.players[0].collected + world.players[1].collected
            real_ids = [c.id for c in everything if not c.is_dummy]
            assert pending.id not in real_ids
            assert sorted(real_ids + [pending.id]) == list(range(48))
        found += 1
        if found >= 15:
            break
    assert found >= 15


def test_determinization_keeps_opponent_pass_tickets():
    """Pass tickets are public. The original code replaced them with real cards."""
    state = _mid_game_state(seed=7, moves=4)
    op = 1 - state.turn
    # Give the opponent two tickets in exchange for two real cards moved to its capture pile.
    moved = state.players[op].hand[:2]
    state.players[op].hand = state.players[op].hand[2:] + [DUMMY_CARD, DUMMY_CARD]
    state.players[op].collected += moved
    rng = np.random.default_rng(0)

    world = determinize(state, rng)

    assert sum(c.is_dummy for c in world.players[op].hand) == 2
    assert len(world.deck) == len(state.deck)
    everything = world.floor + world.deck + world.players[0].hand + world.players[1].hand \
        + world.players[0].collected + world.players[1].collected
    assert _real_ids(everything) == list(range(48))


# ---------------------------------------------------------------------
# Value signs
# ---------------------------------------------------------------------
def test_outcome_value_is_zero_sum_and_scaled():
    state = GameState()
    state.is_ended, state.winner, state.final_score = True, 1, 20
    assert outcome_value(state, 1) == pytest.approx(np.tanh(1.0))
    assert outcome_value(state, 0) == pytest.approx(-np.tanh(1.0))
    state.winner, state.final_score = None, 0
    assert outcome_value(state, 0) == outcome_value(state, 1) == 0.0


def test_selection_maximizes_the_value_of_the_player_to_move():
    """Regression test for the sign error in the original selection rule.

    Children store their value for the player who moves *in the child*. When that is
    the opponent, the parent has to prefer the child with the lowest stored value.
    """
    root = MCTSNode()
    root.turn_player_idx = 0
    root.visit_count = 20
    good_for_opponent, bad_for_opponent = MCTSNode(root, 0.5), MCTSNode(root, 0.5)
    for child, value in ((good_for_opponent, +0.8), (bad_for_opponent, -0.8)):
        child.turn_player_idx = 1
        child.visit_count = 10
        child.value_sum = value * 10
    root.children = {0: good_for_opponent, 1: bad_for_opponent}

    assert root.select_action(c_puct=1.0, legal_actions=[0, 1], mover=0) == 1
    # The same statistics seen by player 1 lead to the other move.
    assert root.select_action(c_puct=1.0, legal_actions=[0, 1], mover=1) == 0

    # A child where the same player moves again (go/stop, floor selection) is not negated.
    same_player = MCTSNode(root, 0.5)
    same_player.turn_player_idx, same_player.visit_count, same_player.value_sum = 0, 10, 9.0
    root.children[2] = same_player
    assert root.select_action(c_puct=1.0, legal_actions=[0, 1, 2], mover=0) == 2


def test_backpropagation_flips_sign_between_players():
    root, child, grandchild = MCTSNode(), None, None
    root.turn_player_idx = 0
    child = MCTSNode(root)
    child.turn_player_idx = 1
    grandchild = MCTSNode(child)
    grandchild.turn_player_idx = 1   # same player again, e.g. a go/stop decision

    MCTSSearcher._backpropagate(grandchild, 0.5)

    assert (grandchild.value_sum, child.value_sum, root.value_sum) == (0.5, 0.5, -0.5)
    assert (grandchild.visit_count, child.visit_count, root.visit_count) == (1, 1, 1)


def _capture_or_discard_state(turn: int) -> GameState:
    """The player to move can complete godori (five points) or throw away a junk card."""
    state = GameState()
    state.turn = turn
    me, op = state.players[turn], state.players[1 - turn]
    feb_bird, feb_junk = card(2, CardType.YUL), card(2, CardType.PI)
    discard = card(6, CardType.PI)
    me.hand = [feb_bird, discard]
    me.collected = [card(4, CardType.YUL), card(8, CardType.YUL)]
    engine._update_score(me)
    state.floor = [feb_junk, card(10, CardType.PI)]

    used = {c.id for c in me.hand + me.collected + state.floor}
    rest = [c for c in FULL_DECK if c.id not in used and c.month not in (2, 6)]
    op.hand = rest[:2]
    state.deck = rest[2:12]
    return state


@pytest.mark.parametrize("turn", [0, 1])
def test_search_prefers_the_scoring_capture(turn):
    """End-to-end sign check: the search must go for its own points, from either seat."""
    state = _capture_or_discard_state(turn)
    capture, discard = card(2, CardType.YUL).id, card(6, CardType.PI).id
    searcher = MCTSSearcher(ScoreDiffEvaluator(), simulations=200, seed=0)

    result = searcher.search(state)

    assert result.best_action() == capture
    assert result.policy[capture] > 0.8
    assert result.policy[capture] + result.policy[discard] == pytest.approx(1.0)
    assert result.root_value > 0


def test_search_with_inverted_q_fails_the_capture_test(monkeypatch):
    """Shows that the test above has teeth: with the original sign it picks the discard."""
    monkeypatch.setattr(MCTSNode, "q_for", lambda self, player: self.q_value)
    state = _capture_or_discard_state(0)
    capture = card(2, CardType.YUL).id
    result = MCTSSearcher(ScoreDiffEvaluator(), simulations=200, seed=0).search(state)
    assert result.policy[capture] < 0.5


def test_search_stops_when_going_cannot_win():
    """Terminal values: with no cards left, go is a draw and stop is a win."""
    state = GameState()
    state.turn = 0
    state.phase = GamePhase.GO_STOP
    state.players[0].collected = [c for c in FULL_DECK if c.type == CardType.KWANG]
    engine._update_score(state.players[0])
    searcher = MCTSSearcher(UniformEvaluator(), simulations=50, seed=0)

    result = searcher.search(state)

    assert result.best_action() == 51
    assert result.policy[51] > 0.9
    assert result.root_value > 0


# ---------------------------------------------------------------------
# Search mechanics
# ---------------------------------------------------------------------
def test_search_result_is_a_distribution_over_legal_actions():
    for seed in range(10):
        state = _mid_game_state(seed)
        if state.is_ended:
            continue
        legal = engine.legal_actions(state)
        result = MCTSSearcher(UniformEvaluator(), simulations=40, seed=seed).search(state, add_noise=True)

        assert result.policy.shape == (53,)
        assert result.policy.sum() == pytest.approx(1.0)
        assert set(np.nonzero(result.policy)[0]) <= set(legal)
        assert result.best_action() in legal
        if len(legal) > 1:
            assert result.visit_counts.sum() == 40


def test_search_does_not_modify_the_root_state():
    state = _mid_game_state(seed=11)
    before = (state.turn, state.phase, [c.id for c in state.floor], [c.id for c in state.deck],
              [[c.id for c in p.hand] for p in state.players],
              [[c.id for c in p.collected] for p in state.players])
    MCTSSearcher(ScoreDiffEvaluator(), simulations=100, seed=0).search(state)
    after = (state.turn, state.phase, [c.id for c in state.floor], [c.id for c in state.deck],
             [[c.id for c in p.hand] for p in state.players],
             [[c.id for c in p.collected] for p in state.players])
    assert before == after


def test_forced_move_needs_no_search():
    class Exploding:
        def evaluate(self, states, histories=None):
            raise AssertionError("a forced move must not call the evaluator")

    state = GameState()
    state.players[0].hand = [card(1, CardType.PI)]
    state.players[1].hand = [card(2, CardType.PI)]
    state.deck = [card(3, CardType.PI)]

    result = MCTSSearcher(Exploding(), simulations=50).search(state)

    assert result.best_action() == card(1, CardType.PI).id
    assert result.policy[card(1, CardType.PI).id] == 1.0


def test_search_is_reproducible_for_a_seed():
    state = _mid_game_state(seed=12)
    a = MCTSSearcher(ScoreDiffEvaluator(), simulations=60, seed=3).search(state, add_noise=True)
    b = MCTSSearcher(ScoreDiffEvaluator(), simulations=60, seed=3).search(state, add_noise=True)
    assert np.array_equal(a.visit_counts, b.visit_counts)


def test_batch_search_handles_roots_in_different_phases():
    states = []
    seed = 0
    while len({s.phase for s in states}) < 2 or len(states) < 6:
        s = _mid_game_state(seed, moves=6 + seed % 9)
        if not s.is_ended:
            states.append(s)
        seed += 1
    searcher = MCTSSearcher(ScoreDiffEvaluator(), simulations=30, seed=0)

    results = searcher.search_batch(states)

    assert len(results) == len(states)
    for state, result in zip(states, results):
        assert result.best_action() in engine.legal_actions(state)
        assert result.policy.sum() == pytest.approx(1.0)


def test_searching_a_finished_game_is_an_error():
    state = GameState()
    state.is_ended = True
    with pytest.raises(ValueError):
        MCTSSearcher(UniformEvaluator(), simulations=5).search(state)


def test_search_only_agent_beats_random_play():
    """Determinized search with the hand-written evaluator, no learning: 40 paired games."""
    agent = MCTSPlayer(MCTSSearcher(ScoreDiffEvaluator(), simulations=50, seed=0), name="mcts-score")
    result = play_match(agent, RandomPlayer(seed=1), num_deals=20, seed=0)
    assert result.games == 40
    assert result.wins >= 28, result.summary()
    assert result.mean_margin > 0


# ---------------------------------------------------------------------
# Perfect-information reference mode
# ---------------------------------------------------------------------
def test_perfect_information_mode_searches_the_true_state(monkeypatch):
    """The reference mode never samples: every leaf is a continuation of the real deal."""
    state = _mid_game_state(seed=13)
    true_deck = [c.id for c in state.deck]
    op = 1 - state.turn
    true_op_hand = {c.id for c in state.players[op].hand}
    leaves = []

    class Spy(ScoreDiffEvaluator):
        def evaluate(self, states, histories=None):
            leaves.extend(states)
            return super().evaluate(states, histories)

    searcher = MCTSSearcher(Spy(), simulations=60, seed=0, reveal="all")
    monkeypatch.setattr(searcher, "determinize", lambda s: pytest.fail("must not sample a world"))

    result = searcher.search(state)

    assert result.best_action() in engine.legal_actions(state)
    assert len(leaves) > 10
    for leaf in leaves:
        deck = [c.id for c in leaf.deck]
        assert deck == true_deck[:len(deck)], "the deck is drawn from its end, in the real order"
        assert {c.id for c in leaf.players[op].hand} <= true_op_hand
    assert [c.id for c in state.deck] == true_deck, "the root state is untouched"


def test_default_search_does_sample():
    state = _mid_game_state(seed=13)
    op = 1 - state.turn
    true_op_hand = {c.id for c in state.players[op].hand if not c.is_dummy}
    seen = []

    class Spy(ScoreDiffEvaluator):
        def evaluate(self, states, histories=None):
            seen.extend(states)
            return super().evaluate(states, histories)

    MCTSSearcher(Spy(), simulations=40, seed=0).search(state)
    # Leaves reached after the searcher's own first move still hold the opponent's sampled hand.
    assert any(not {c.id for c in leaf.players[op].hand if not c.is_dummy} <= true_op_hand for leaf in seen)


def test_hand_reveal_keeps_the_opponent_hand_and_shuffles_the_deck():
    state = _mid_game_state(seed=13)
    op = 1 - state.turn
    true_op_hand = {c.id for c in state.players[op].hand}
    true_deck = [c.id for c in state.deck]
    searcher = MCTSSearcher(ScoreDiffEvaluator(), simulations=1, seed=0, reveal="hand")

    worlds = [searcher._sample_world(state) for _ in range(30)]

    for world in worlds:
        assert {c.id for c in world.players[op].hand} == true_op_hand
        assert sorted(c.id for c in world.deck) == sorted(true_deck)
    assert len({tuple(c.id for c in w.deck) for w in worlds}) > 20, "deck order is resampled"
    assert [c.id for c in state.deck] == true_deck


def test_unknown_reveal_mode_is_rejected():
    with pytest.raises(ValueError):
        MCTSSearcher(ScoreDiffEvaluator(), reveal="everything")
