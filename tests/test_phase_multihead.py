"""Phase channels and phase-specific policy heads.

1. The encoder writes the phase into channels 13-15.
2. The network routes each phase to its own head and masks every other action.
3. The evaluator and the search respect that routing.
"""
import numpy as np
import torch

from core.card import FULL_DECK
from core.encoder import ObservationEncoder
from core.game_state import GameState, GamePhase
from agents.evaluators import NetworkEvaluator
from agents.mcts.search import MCTSSearcher
from agents.networks.model import MASK_VALUE, MatgoNet

C_PHASE_PLAY, C_PHASE_SELECT, C_PHASE_GOSTOP = 13, 14, 15
SMALL = dict(d_model=32, card_layers=1, temporal_layers=1)


def make_state(phase: GamePhase) -> GameState:
    state = GameState()
    state.turn = 0
    state.phase = phase
    state.players[0].hand = FULL_DECK[:7]
    state.players[1].hand = FULL_DECK[7:14]
    state.floor = FULL_DECK[14:22]
    state.deck = FULL_DECK[22:]
    if phase == GamePhase.SELECT_FLOOR:
        # A fourth-month card was played and two fourth-month cards lie on the floor.
        state.players[0].hand = FULL_DECK[:7]
        state.pending_hand_card = FULL_DECK[12]
        state.floor = [FULL_DECK[13], FULL_DECK[14]] + FULL_DECK[16:22]
        state.players[1].hand = FULL_DECK[7:12] + FULL_DECK[22:24]
        state.deck = [FULL_DECK[15]] + FULL_DECK[24:]
    return state


def test_encoder_channels():
    obs = ObservationEncoder.encode(make_state(GamePhase.PLAY_CARD))
    assert obs.shape == (32, 48)
    assert obs.dtype == np.float32


def test_phase_encoding():
    expected = {
        GamePhase.PLAY_CARD: (1.0, 0.0, 0.0),
        GamePhase.SELECT_FLOOR: (0.0, 1.0, 0.0),
        GamePhase.GO_STOP: (0.0, 0.0, 1.0),
    }
    for phase, (play, select, gostop) in expected.items():
        obs = ObservationEncoder.encode(make_state(phase))
        assert np.all(obs[C_PHASE_PLAY, :] == play), phase
        assert np.all(obs[C_PHASE_SELECT, :] == select), phase
        assert np.all(obs[C_PHASE_GOSTOP, :] == gostop), phase


def _dummy_obs(phase_channel: int, batch_size: int = 4) -> torch.Tensor:
    """Random observations with a valid phase one-hot and a binary hand channel."""
    torch.manual_seed(0)
    dummy = torch.rand(batch_size, 32, 48)
    dummy[:, [C_PHASE_PLAY, C_PHASE_SELECT, C_PHASE_GOSTOP], :] = 0.0
    dummy[:, phase_channel, :] = 1.0
    dummy[:, 0, :] = 0.0
    dummy[:, 0, :10] = 1.0  # cards 0..9 are in the hand
    return dummy


def test_multihead_policy():
    """Each phase exposes exactly its own actions; everything else is masked."""
    model = MatgoNet(**SMALL).eval()
    batch_size = 4

    with torch.no_grad():
        policy_play, value_play = model.forward_single(_dummy_obs(C_PHASE_PLAY))
        assert policy_play.shape == (batch_size, 53)
        assert value_play.shape == (batch_size, 1)
        assert (policy_play[:, :10] > MASK_VALUE).all(), "hand cards must be playable"
        assert (policy_play[:, 10:48] == MASK_VALUE).all(), "cards outside the hand must be masked"
        assert (policy_play[:, 48:52] == MASK_VALUE).all(), "select and go/stop must be masked"
        assert (policy_play[:, 52] > MASK_VALUE).all(), "pass belongs to the play phase"

        policy_select, _ = model.forward_single(_dummy_obs(C_PHASE_SELECT))
        assert (policy_select[:, 48:50] > MASK_VALUE).all()
        assert (policy_select[:, :48] == MASK_VALUE).all()
        assert (policy_select[:, 50:] == MASK_VALUE).all()

        policy_gostop, _ = model.forward_single(_dummy_obs(C_PHASE_GOSTOP))
        assert (policy_gostop[:, 50:52] > MASK_VALUE).all()
        assert (policy_gostop[:, :50] == MASK_VALUE).all()
        assert (policy_gostop[:, 52] == MASK_VALUE).all()


def test_mixed_phase_batch_matches_single_phase_batches():
    """Training batches mix phases; routing must not depend on what else is in the batch."""
    model = MatgoNet(**SMALL).eval()
    parts = [_dummy_obs(c, batch_size=2) for c in (C_PHASE_PLAY, C_PHASE_SELECT, C_PHASE_GOSTOP)]

    with torch.no_grad():
        mixed_policy, mixed_value = model.forward_single(torch.cat(parts))
        for i, part in enumerate(parts):
            policy, value = model.forward_single(part)
            assert torch.allclose(mixed_policy[2 * i:2 * i + 2], policy, atol=1e-5)
            assert torch.allclose(mixed_value[2 * i:2 * i + 2], value, atol=1e-5)


def test_mcts_phase_routing():
    """Real encoded states reach the right head."""
    model = MatgoNet(**SMALL).eval()

    def logits_for(phase):
        obs = ObservationEncoder.encode(make_state(phase))
        with torch.no_grad():
            policy, _ = model.forward_single(torch.from_numpy(obs).unsqueeze(0))
        return policy[0]

    policy = logits_for(GamePhase.PLAY_CARD)
    assert (policy[:7] > MASK_VALUE).all(), "the seven hand cards are playable"
    assert (policy[7:48] == MASK_VALUE).all()
    assert policy[52] > MASK_VALUE
    assert (policy[48:52] == MASK_VALUE).all()

    policy = logits_for(GamePhase.SELECT_FLOOR)
    assert (policy[48:50] > MASK_VALUE).all()
    assert (policy[:48] == MASK_VALUE).all()
    assert (policy[50:] == MASK_VALUE).all()

    policy = logits_for(GamePhase.GO_STOP)
    assert (policy[50:52] > MASK_VALUE).all()
    assert (policy[:50] == MASK_VALUE).all()
    assert policy[52] == MASK_VALUE


def test_mcts_predict():
    """The evaluator returns one logit vector and one bounded value per state."""
    evaluator = NetworkEvaluator(MatgoNet(**SMALL))
    state = make_state(GamePhase.PLAY_CARD)

    logits, values = evaluator.evaluate([state])

    assert logits.shape == (1, 53)
    assert values.shape == (1,)
    assert -1.0 <= values[0] <= 1.0
    hand_ids = [c.id for c in state.players[0].hand]
    assert (logits[0, hand_ids] > MASK_VALUE).all()


def test_mcts_batch_predict():
    """A batch that mixes phases is evaluated in one call."""
    evaluator = NetworkEvaluator(MatgoNet(**SMALL))
    states = [make_state(GamePhase.PLAY_CARD), make_state(GamePhase.PLAY_CARD),
              make_state(GamePhase.SELECT_FLOOR), make_state(GamePhase.GO_STOP)]

    policies, values = evaluator.evaluate(states)

    assert policies.shape == (4, 53)
    assert values.shape == (4,)

    for i in range(2):
        play_valid = np.concatenate([policies[i, :48], policies[i, 52:53]])
        play_invalid = policies[i, 48:52]
        assert play_valid.max() > play_invalid.max()
        assert (play_invalid == MASK_VALUE).all()

    select_invalid = np.concatenate([policies[2, :48], policies[2, 50:]])
    assert policies[2, 48:50].min() > select_invalid.max()
    assert (select_invalid == MASK_VALUE).all()

    gostop_invalid = np.concatenate([policies[3, :50], policies[3, 52:]])
    assert policies[3, 50:52].min() > gostop_invalid.max()
    assert (gostop_invalid == MASK_VALUE).all()


def test_full_mcts_search():
    """A network-guided search returns a legal action and a proper distribution."""
    searcher = MCTSSearcher(NetworkEvaluator(MatgoNet(**SMALL)), simulations=50, c_puct=1.5, seed=0)
    state = make_state(GamePhase.PLAY_CARD)

    result = searcher.search(state, add_noise=True)

    valid_actions = [c.id for c in state.players[0].hand]
    assert result.best_action() in valid_actions
    assert abs(result.policy.sum() - 1.0) < 1e-5
    assert set(np.nonzero(result.policy)[0]) <= set(valid_actions)
    assert result.visit_counts.sum() == 50
