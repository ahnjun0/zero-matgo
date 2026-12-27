"""Self-play data, training targets and one pass through the training loop."""
import csv
import math
import os

import numpy as np
import pytest
import torch

from core.encoder import ObservationEncoder as Enc
from agents.evaluators import NetworkEvaluator, ScoreDiffEvaluator
from agents.mcts.search import MCTSSearcher
from agents.networks.model import MASK_VALUE, MatgoNet, load_checkpoint
from agents.selfplay import Trajectory, generate_selfplay_data
import train as train_module
from train import ReplayBuffer, SelfPlayDataset, TrainConfig, collate, compute_loss

SMALL = dict(d_model=32, card_layers=1, temporal_layers=1, max_seq_len=16)


@pytest.fixture(scope="module")
def selfplay():
    searcher = MCTSSearcher(ScoreDiffEvaluator(), simulations=20, seed=0)
    return generate_selfplay_data(searcher, num_games=12, max_seq_len=16, seed=0)


def test_trajectories_are_well_formed(selfplay):
    trajectories, stats = selfplay
    assert stats.games == 12
    assert len(trajectories) == 24, "one trajectory per player per game"
    assert sum(len(t) for t in trajectories) == stats.total_steps

    for traj in trajectories:
        assert traj.frames.shape[1:] == (32, 48) and traj.frames.dtype == np.float32
        assert traj.policies.shape == (len(traj), 53)
        assert np.allclose(traj.policies.sum(axis=1), 1.0, atol=1e-5)
        assert -1.0 <= traj.value <= 1.0


def test_policy_targets_only_cover_legal_actions(selfplay):
    for traj in selfplay[0]:
        for frame, policy in zip(traj.frames, traj.policies):
            support = set(np.nonzero(policy)[0])
            if frame[Enc.C_PHASE_PLAY, 0] == 1:
                assert support <= set(np.nonzero(frame[Enc.C_MY_HAND])[0]) | {52}
            elif frame[Enc.C_PHASE_SELECT, 0] == 1:
                assert support <= {48, 49}
            else:
                assert support <= {50, 51}


def test_value_targets_are_zero_sum_per_game(selfplay):
    trajectories, stats = selfplay
    decisive = 0
    for a, b in zip(trajectories[0::2], trajectories[1::2]):
        assert a.value == pytest.approx(-b.value)
        if a.value != 0:
            decisive += 1
            # |value| = tanh(payout / 20) for an integer payout of at least 7 points.
            payout = 20 * math.atanh(abs(a.value))
            assert payout >= 6.99 or abs(a.value) > 0.999
    assert decisive == stats.decisive


def test_a_player_only_ever_sees_its_own_hand(selfplay):
    """Regression test for the hidden-information leak in the original training data.

    The original pipeline stacked the observations of *both* players into one input
    sequence, so each sample contained the opponent's hand from the previous step.
    Here every frame of a trajectory is one player's own view: its hand can only
    shrink, and it never holds a card the opponent holds in the same game.
    """
    trajectories, _ = selfplay
    for mine, theirs in zip(trajectories[0::2], trajectories[1::2]):
        my_cards = set(np.nonzero(mine.frames[:, Enc.C_MY_HAND].sum(axis=0))[0])
        their_cards = set(np.nonzero(theirs.frames[:, Enc.C_MY_HAND].sum(axis=0))[0])
        assert not my_cards & their_cards

    for traj in trajectories:
        hands = [set(np.nonzero(f[Enc.C_MY_HAND])[0]) for f in traj.frames]
        for earlier, later in zip(hands, hands[1:]):
            assert later <= earlier


def test_dataset_builds_prefix_sequences():
    frames = np.arange(5, dtype=np.float32)[:, None, None] * np.ones((5, 32, 48), dtype=np.float32)
    policies = np.eye(53, dtype=np.float32)[:5]
    traj = Trajectory(frames=frames, policies=policies, value=0.5)

    dataset = SelfPlayDataset([traj], max_seq_len=3, history_dropout=0.0)
    assert len(dataset) == 5
    for t in range(5):
        seq, policy, value = dataset[t]
        expected = list(range(max(0, t - 2), t + 1))          # at most 3 frames, ending at t
        assert [int(f[0, 0]) for f in seq] == expected
        assert np.array_equal(policy, policies[t]) and value == 0.5

    # With full history dropout every sample is the current frame alone.
    single = SelfPlayDataset([traj], max_seq_len=3, history_dropout=1.0, seed=0)
    for t in range(5):
        seq, _, _ = single[t]
        assert [int(f[0, 0]) for f in seq] == [t]


def test_collate_pads_to_the_longest_sequence():
    frames = np.ones((4, 32, 48), dtype=np.float32)
    traj = Trajectory(frames=frames, policies=np.eye(53, dtype=np.float32)[:4], value=-1.0)
    dataset = SelfPlayDataset([traj], max_seq_len=8)

    obs, lengths, policies, values = collate([dataset[0], dataset[3]])

    assert obs.shape == (2, 4, 32, 48)
    assert lengths.tolist() == [1, 4]
    assert obs[0, 1:].abs().sum() == 0, "padding frames are zero"
    assert policies.shape == (2, 53) and values.shape == (2, 1)


def test_replay_buffer_drops_oldest_trajectories():
    def traj(n):
        return Trajectory(np.zeros((n, 32, 48), np.float32), np.zeros((n, 53), np.float32), 0.0)

    buffer = ReplayBuffer(capacity=10)
    buffer.extend([traj(4), traj(4)])
    assert len(buffer) == 8
    buffer.extend([traj(4)])
    assert len(buffer) == 8 and len(buffer.trajectories) == 2


def test_loss_ignores_masked_actions_and_decreases_when_fitting(selfplay):
    trajectories, _ = selfplay
    torch.manual_seed(0)
    model = MatgoNet(**SMALL)
    dataset = SelfPlayDataset(trajectories, max_seq_len=16)
    batch = collate([dataset[i] for i in range(0, len(dataset), max(1, len(dataset) // 48))][:48])

    # No target mass on an action the network masks, otherwise the loss would explode.
    with torch.no_grad():
        logits, _ = model(batch[0], batch[1])
    assert (batch[2][logits == MASK_VALUE] == 0).all()

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    losses = []
    for _ in range(40):
        loss, loss_pi, loss_v = compute_loss(model, batch, 1.0, 3.0)
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.7 * losses[0]


def test_network_selfplay_runs_with_history():
    torch.manual_seed(0)
    model = MatgoNet(**SMALL)
    searcher = MCTSSearcher(NetworkEvaluator(model), simulations=8, seed=0)
    trajectories, stats = generate_selfplay_data(searcher, num_games=3, max_seq_len=16, seed=1)
    assert stats.games == 3 and len(trajectories) == 6


def test_training_loop_end_to_end(tmp_path):
    """Two tiny iterations: self-play, optimization, evaluation, checkpoint, metrics."""
    run_dir = str(tmp_path / "run")
    cfg = TrainConfig(
        iterations=2, games_per_iter=4, simulations=8, batch_size=16, epochs=1,
        d_model=32, card_layers=1, temporal_layers=1, max_seq_len=16,
        eval_every=1, eval_deals=2, eval_sims=8, eval_opponent="random",
        checkpoint_every=1, run_dir=run_dir, device="cpu", seed=0)

    train_module.train(cfg)

    for name in ("latest.pt", "best.pt", "iter_0001.pt", "iter_0002.pt", "config.json", "train.log"):
        assert os.path.exists(os.path.join(run_dir, name)), name
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    # Row 0 is the evaluation of the untrained network, before any training.
    assert [r["iteration"] for r in rows] == ["0", "1", "2"]
    assert rows[0]["loss"] == "" and rows[0]["eval_win_rate"] != ""
    assert all(math.isfinite(float(r["loss"])) for r in rows[1:])
    assert all(r["eval_win_rate"] != "" for r in rows)

    model, extra = load_checkpoint(os.path.join(run_dir, "latest.pt"))
    assert extra["iteration"] == 2 and model.config.d_model == 32

    # Resuming continues from the stored iteration.
    cfg_resume = TrainConfig(**{**cfg.__dict__, "iterations": 3,
                                "resume": os.path.join(run_dir, "latest.pt")})
    train_module.train(cfg_resume)
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        assert [r["iteration"] for r in csv.DictReader(f)] == ["0", "1", "2", "3"]


def test_cli_presets_and_overrides():
    cfg = train_module.parse_args(["--preset", "smoke", "--simulations", "5", "--run-dir", "x"])
    assert cfg.simulations == 5 and cfg.run_dir == "x"
    assert cfg.d_model == train_module.PRESETS["smoke"]["d_model"]
    assert train_module.parse_args([]).simulations == TrainConfig().simulations


def test_training_runs_without_history(tmp_path):
    """Regression: --max-seq-len 1 crashed on the second move of the first self-play game."""
    run_dir = str(tmp_path / "nohist")
    cfg = TrainConfig(
        iterations=1, games_per_iter=3, simulations=6, batch_size=16, epochs=1,
        d_model=32, card_layers=1, temporal_layers=1, max_seq_len=1,
        eval_every=1, eval_deals=1, eval_sims=6, eval_opponent="random",
        checkpoint_every=0, run_dir=run_dir, device="cpu", seed=0)

    train_module.train(cfg)

    model, _ = load_checkpoint(os.path.join(run_dir, "latest.pt"))
    assert model.max_seq_len == 1
    with open(os.path.join(run_dir, "metrics.csv")) as f:
        assert [r["iteration"] for r in csv.DictReader(f)] == ["0", "1"]
