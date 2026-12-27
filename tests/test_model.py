"""Network interface: shapes, sequence handling, padding, checkpoints."""
import numpy as np
import pytest
import torch

from core.encoder import ObservationEncoder as Enc
from envs.matgo_env import MatgoEnv
from agents.evaluators import NetworkEvaluator, pad_sequences
from agents.networks.model import MASK_VALUE, MatgoNet, ModelConfig, load_checkpoint, save_checkpoint

SMALL = dict(d_model=32, card_layers=1, temporal_layers=1, max_seq_len=8)


def _game_frames(seed: int, n: int) -> np.ndarray:
    """Observations of seat 0 at its first n decisions of a random game."""
    env = MatgoEnv()
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    frames = []
    while not env.state.is_ended and len(frames) < n:
        if env.state.turn == 0:
            frames.append(Enc.encode(env.state))
        env.step(int(rng.choice(env.legal_actions())))
    return np.stack(frames)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return MatgoNet(**SMALL).eval()


def test_output_shapes_and_value_range(model):
    obs = torch.from_numpy(np.stack([_game_frames(s, 4) for s in range(3)]))   # (3, 4, 32, 48)
    with torch.no_grad():
        policy, value = model(obs)
    assert policy.shape == (3, 53)
    assert value.shape == (3, 1)
    assert torch.isfinite(policy).all()
    assert ((value >= -1) & (value <= 1)).all()


def test_value_head_starts_at_zero(model):
    obs = torch.from_numpy(_game_frames(0, 3)).unsqueeze(0)
    with torch.no_grad():
        _, value = model(obs)
    assert torch.all(value == 0)


def test_three_dimensional_input_is_rejected_with_a_clear_message(model):
    obs = torch.from_numpy(_game_frames(0, 1)[0]).unsqueeze(0)     # (1, 32, 48)
    with pytest.raises(ValueError, match="forward_single"):
        model(obs)


def test_forward_single_equals_a_sequence_of_length_one(model):
    obs = torch.from_numpy(_game_frames(1, 1))                      # (1, 32, 48)
    with torch.no_grad():
        p1, v1 = model.forward_single(obs)
        p2, v2 = model(obs.unsqueeze(1), torch.tensor([1]))
    assert torch.equal(p1, p2) and torch.equal(v1, v2)


def test_padding_does_not_change_the_output():
    """A sample must give the same result alone and padded inside a longer batch."""
    torch.manual_seed(0)
    model = MatgoNet(**SMALL).eval()
    # Give the value head non-zero weights so the comparison is not trivially 0 == 0.
    torch.nn.init.normal_(model.value_head[3].weight, std=0.5)

    short, long = _game_frames(2, 2), _game_frames(3, 6)
    batch, lengths = pad_sequences([short, long])
    with torch.no_grad():
        p_batch, v_batch = model(torch.from_numpy(batch), torch.from_numpy(lengths))
        p_short, v_short = model(torch.from_numpy(short).unsqueeze(0), torch.tensor([2]))
        p_long, v_long = model(torch.from_numpy(long).unsqueeze(0), torch.tensor([6]))

    assert torch.allclose(p_batch[0], p_short[0], atol=1e-5)
    assert torch.allclose(v_batch[0], v_short[0], atol=1e-5)
    assert torch.allclose(p_batch[1], p_long[0], atol=1e-5)
    assert torch.allclose(v_batch[1], v_long[0], atol=1e-5)

    # Garbage in the padded frames must be ignored as well.
    batch[0, 2:] = 123.0
    with torch.no_grad():
        p_garbage, v_garbage = model(torch.from_numpy(batch), torch.from_numpy(lengths))
    assert torch.allclose(p_garbage[0], p_short[0], atol=1e-5)
    assert torch.allclose(v_garbage[0], v_short[0], atol=1e-5)


def test_history_reaches_the_output():
    """The temporal level is wired in: a different past changes the prediction."""
    torch.manual_seed(0)
    model = MatgoNet(**SMALL).eval()
    torch.nn.init.normal_(model.value_head[3].weight, std=0.5)

    frames_a, frames_b = _game_frames(4, 5), _game_frames(5, 5)
    current = frames_a[-1:]
    seq_a = np.concatenate([frames_a[:-1], current])[None]
    seq_b = np.concatenate([frames_b[:-1], current])[None]
    with torch.no_grad():
        _, v_a = model(torch.from_numpy(seq_a))
        _, v_b = model(torch.from_numpy(seq_b))
        _, v_single = model.forward_single(torch.from_numpy(current))
    assert not torch.allclose(v_a, v_b)
    assert not torch.allclose(v_a, v_single)


def test_only_the_final_frame_decides_the_legal_actions(model):
    frames = _game_frames(6, 4)
    with torch.no_grad():
        policy, _ = model(torch.from_numpy(frames).unsqueeze(0))
    hand = set(np.nonzero(frames[-1, Enc.C_MY_HAND])[0])
    open_actions = set(np.nonzero((policy[0] > MASK_VALUE).numpy())[0])
    phase_play = frames[-1, Enc.C_PHASE_PLAY, 0] == 1
    if phase_play:
        assert open_actions == hand | {52}


def test_sequence_longer_than_max_is_rejected(model):
    obs = torch.zeros(1, model.max_seq_len + 1, 32, 48)
    with pytest.raises(ValueError, match="max_seq_len"):
        model(obs)


def test_every_parameter_receives_gradient():
    """A batch with all three phases must train every head."""
    torch.manual_seed(0)
    model = MatgoNet(**SMALL).train()
    # The value head's output layer is zero at init, which blocks its input gradients.
    torch.nn.init.normal_(model.value_head[3].weight, std=0.1)

    obs = torch.rand(6, 2, 32, 48)
    obs[:, :, [Enc.C_PHASE_PLAY, Enc.C_PHASE_SELECT, Enc.C_PHASE_GOSTOP], :] = 0
    obs[0:2, :, Enc.C_PHASE_PLAY, :] = 1
    obs[2:4, :, Enc.C_PHASE_SELECT, :] = 1
    obs[4:6, :, Enc.C_PHASE_GOSTOP, :] = 1
    obs[:, :, Enc.C_MY_HAND, :] = 0
    obs[:, :, Enc.C_MY_HAND, :5] = 1
    obs[:, :, [Enc.C_SELECT_LEFT, Enc.C_SELECT_RIGHT], :] = 0
    obs[2, :, Enc.C_SELECT_LEFT, 20] = 1       # sample 2 has both candidates marked
    obs[2, :, Enc.C_SELECT_RIGHT, 21] = 1      # sample 3 has none and uses the fallback head

    policy, value = model(obs)
    legal = policy > MASK_VALUE
    loss = -(torch.log_softmax(policy, dim=1) * legal).sum() + value.pow(2).sum()
    loss.backward()

    grads = {n: (0.0 if p.grad is None else p.grad.abs().sum().item()) for n, p in model.named_parameters()}
    # The output bias of the select scorer is added to both candidate cards, so it
    # cancels in the softmax over the two. Its gradient is zero up to rounding.
    inert = "policy_head_select_scorer.3.bias"
    assert grads[inert] < 1e-5
    missing = [n for n, g in grads.items() if g < 1e-7 and n != inert]
    assert missing == []


def test_checkpoint_round_trip(tmp_path, model):
    torch.nn.init.normal_(model.value_head[3].weight, std=0.5)
    path = tmp_path / "model.pt"
    save_checkpoint(str(path), model, iteration=7)

    loaded, extra = load_checkpoint(str(path))

    assert extra["iteration"] == 7
    assert loaded.config == model.config
    obs = torch.from_numpy(_game_frames(7, 3)).unsqueeze(0)
    with torch.no_grad():
        p0, v0 = model(obs)
        p1, v1 = loaded.eval()(obs)
    assert torch.equal(p0, p1) and torch.equal(v0, v1)


def test_loading_a_foreign_file_fails_clearly(tmp_path):
    path = tmp_path / "raw_state_dict.pt"
    torch.save(MatgoNet(**SMALL).state_dict(), str(path))
    with pytest.raises(ValueError, match="save_checkpoint"):
        load_checkpoint(str(path))


def test_model_config_overrides():
    model = MatgoNet(ModelConfig(d_model=64), card_layers=2, temporal_layers=1)
    assert (model.config.d_model, model.config.card_layers, model.config.temporal_layers) == (64, 2, 1)


def test_evaluator_uses_history_and_truncates_it():
    torch.manual_seed(0)
    model = MatgoNet(**SMALL)
    torch.nn.init.normal_(model.value_head[3].weight, std=0.5)
    evaluator = NetworkEvaluator(model)

    env = MatgoEnv()
    env.reset(seed=8)
    state = env.state
    history = _game_frames(9, 5)
    long_history = np.concatenate([_game_frames(10, 6), history])   # longer than max_seq_len - 1

    _, v_plain = evaluator.evaluate([state])
    _, v_hist = evaluator.evaluate([state], [history])
    _, v_none = evaluator.evaluate([state], [None])
    _, v_long = evaluator.evaluate([state], [long_history])
    _, v_tail = evaluator.evaluate([state], [long_history[-7:]])

    assert v_plain[0] == v_none[0]
    assert v_plain[0] != v_hist[0]
    assert v_long[0] == pytest.approx(v_tail[0], abs=1e-6)


# ---------------------------------------------------------------------
# History truncation
# ---------------------------------------------------------------------
def test_history_tail_keeps_what_fits_before_the_current_frame():
    from agents.evaluators import history_tail
    frames = [0, 1, 2, 3, 4]
    assert history_tail(frames, max_seq_len=1) == []          # no room for history
    assert history_tail(frames, max_seq_len=2) == [4]
    assert history_tail(frames, max_seq_len=4) == [2, 3, 4]
    assert history_tail(frames, max_seq_len=6) == frames
    assert history_tail(frames, max_seq_len=32) == frames
    assert history_tail([], max_seq_len=1) == []
    assert len(history_tail(np.zeros((5, 32, 48)), max_seq_len=1)) == 0


def test_a_model_without_history_can_be_given_one():
    """Regression: with max_seq_len == 1 the evaluator used to pass the whole history on."""
    model = MatgoNet(d_model=32, card_layers=1, temporal_layers=1, max_seq_len=1)
    evaluator = NetworkEvaluator(model)
    env = MatgoEnv()
    env.reset(seed=8)

    _, with_history = evaluator.evaluate([env.state], [_game_frames(9, 5)])
    _, without = evaluator.evaluate([env.state])

    assert with_history[0] == without[0]
