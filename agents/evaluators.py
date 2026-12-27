"""Leaf evaluators for the MCTS.

An evaluator maps game states to ``(policy_logits, values)``:
``policy_logits`` has shape (B, 53) and ``values`` shape (B,), each value being the
expected outcome for the player to move in that state, in [-1, 1].
"""
from contextlib import nullcontext
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from core.consts import NUM_ACTIONS
from core.encoder import ObservationEncoder
from core.game_state import GameState


class UniformEvaluator:
    """Uniform prior and zero value. The search is then driven by terminal outcomes only."""

    def evaluate(self, states: Sequence[GameState], histories=None) -> Tuple[np.ndarray, np.ndarray]:
        n = len(states)
        return np.zeros((n, NUM_ACTIONS), dtype=np.float32), np.zeros(n, dtype=np.float32)


class ScoreDiffEvaluator:
    """Hand-written evaluator: uniform prior, value from the public score difference.

    value = tanh(score_weight * (my score - opponent score)
                 + capture_weight * (my captured cards - opponent captured cards))

    It reads only public information and involves no learning. The two weights were
    set by hand and not tuned. It exists to exercise and sanity-check the search
    independently of the network, and to serve as a search-only baseline.
    """

    def __init__(self, score_weight: float = 0.3, capture_weight: float = 0.08):
        self.score_weight = score_weight
        self.capture_weight = capture_weight

    def evaluate(self, states: Sequence[GameState], histories=None) -> Tuple[np.ndarray, np.ndarray]:
        values = np.empty(len(states), dtype=np.float32)
        for i, s in enumerate(states):
            me, op = s.players[s.turn], s.players[1 - s.turn]
            values[i] = np.tanh(
                self.score_weight * (me.score - op.score)
                + self.capture_weight * (len(me.collected) - len(op.collected)))
        return np.zeros((len(states), NUM_ACTIONS), dtype=np.float32), values


class NetworkEvaluator:
    """Evaluates states with a ``MatgoNet``.

    Every state is encoded from the point of view of its player to move. If a
    history is given for a state, the network sees that player's last observations
    followed by the current one; otherwise it sees the current observation alone.
    """

    def __init__(self, model, device="cpu"):
        self.model = model.to(device)
        self.model.eval()
        self.device = torch.device(device)
        self.max_seq_len = model.max_seq_len

    def _autocast(self):
        # Mixed precision only on CUDA. MPS and CPU run in float32.
        if self.device.type == "cuda":
            return torch.autocast("cuda")
        return nullcontext()

    @torch.no_grad()
    def evaluate(self, states: Sequence[GameState],
                 histories: Optional[Sequence[Optional[np.ndarray]]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
        if len(states) == 0:
            return np.zeros((0, NUM_ACTIONS), dtype=np.float32), np.zeros(0, dtype=np.float32)

        sequences = []
        for i, state in enumerate(states):
            obs = ObservationEncoder.encode(state)[None]            # (1, 32, 48)
            hist = histories[i] if histories is not None else None
            if hist is not None:
                hist = history_tail(hist, self.max_seq_len)
                if len(hist) > 0:
                    obs = np.concatenate([hist, obs], axis=0)
            sequences.append(obs)

        obs_batch, seq_lengths = pad_sequences(sequences)
        obs_tensor = torch.from_numpy(obs_batch).to(self.device)
        len_tensor = torch.from_numpy(seq_lengths).to(self.device)

        with self._autocast():
            logits, values = self.model(obs_tensor, len_tensor)

        return logits.float().cpu().numpy(), values.float().squeeze(1).cpu().numpy()


def history_tail(frames, max_seq_len: int):
    """The earlier observations that fit in front of the current one: the last ``max_seq_len - 1``.

    Written without a negative slice on purpose: ``frames[-0:]`` is the whole
    sequence, which made a model with ``max_seq_len == 1`` receive its full history.
    """
    keep = max_seq_len - 1
    return frames[max(0, len(frames) - keep):] if keep > 0 else frames[:0]


def pad_sequences(sequences: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Left-align (T_i, 32, 48) arrays into (B, T_max, 32, 48) and return the lengths."""
    lengths = np.asarray([len(s) for s in sequences], dtype=np.int64)
    batch = np.zeros((len(sequences), int(lengths.max()), *sequences[0].shape[1:]), dtype=np.float32)
    for i, seq in enumerate(sequences):
        batch[i, :len(seq)] = seq
    return batch, lengths
