import math
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from core.consts import NUM_ACTIONS, NUM_CARDS
from core.encoder import ObservationEncoder as Enc

# Logit assigned to illegal actions. Large enough to vanish under softmax and
# small enough to stay finite in float16 (mixed-precision inference on CUDA).
MASK_VALUE = -1e4


@dataclass
class ModelConfig:
    input_channels: int = Enc.TOTAL_CHANNELS
    d_model: int = 256
    nhead: int = 4
    card_layers: int = 6
    temporal_layers: int = 3
    max_seq_len: int = 32
    dropout: float = 0.1


class MatgoNet(nn.Module):
    """Two-level Transformer with phase-specific policy heads and a value head.

    Level 1 (card Transformer) treats the 48 cards of one observation as tokens and
    models relations between them: which hand cards match the floor, which sets are
    close to complete. Level 2 (temporal Transformer) runs over the mean-pooled
    summaries of the player's past observations. Its output at the current step is
    fused back into the card tokens of the current observation.

    Input:  ``obs_sequence`` of shape (B, T, 32, 48), left-aligned, with
            ``seq_lengths`` (B,) giving the number of real frames per sample.
    Output: ``policy_logits`` (B, 53) with illegal actions set to ``MASK_VALUE``,
            and ``value`` (B, 1) in [-1, 1] for the player to move.

    The three decision types use different heads: a per-card scorer for playing a
    card, a scorer over the two candidate cards for a floor selection, and a pooled
    head for go/stop. The phase is read from the observation, so a batch may mix phases.
    """

    def __init__(self, config: Optional[ModelConfig] = None, **overrides):
        super().__init__()
        config = config or ModelConfig()
        if overrides:
            config = ModelConfig(**{**asdict(config), **overrides})
        self.config = config

        d_model = config.d_model
        self.d_model = d_model
        self.num_cards = NUM_CARDS
        self.max_seq_len = config.max_seq_len

        # Level 1: card Transformer
        self.card_embed = nn.Linear(config.input_channels, d_model)
        self.card_pos_embed = nn.Parameter(torch.randn(1, NUM_CARDS, d_model) * 0.02)
        self.card_transformer = nn.TransformerEncoder(
            self._encoder_layer(config), num_layers=config.card_layers, enable_nested_tensor=False)
        self.card_out_norm = nn.LayerNorm(d_model)

        # Level 2: temporal Transformer
        self.register_buffer(
            'temporal_pos_embed', self._create_sinusoidal_pe(config.max_seq_len, d_model))
        self.temporal_transformer = nn.TransformerEncoder(
            self._encoder_layer(config), num_layers=config.temporal_layers, enable_nested_tensor=False)
        self.temporal_out_norm = nn.LayerNorm(d_model)

        # Fusion of the current card tokens with the temporal context
        self.context_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d_model, d_model),
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        # Policy heads
        self.policy_head_play = self._head(d_model, d_model, 1, config.dropout)            # per card
        self.policy_head_select_scorer = self._head(d_model, d_model, 1, config.dropout)   # per card
        self.policy_head_select_fallback = self._head(d_model, d_model // 2, 2, config.dropout)
        self.policy_head_gostop = self._head(d_model, d_model // 2, 2, config.dropout)
        self.policy_head_pass = self._head(d_model, d_model // 2, 1, config.dropout)

        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d_model, 1),
            nn.Tanh(),
        )

        self._init_weights()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _encoder_layer(config: ModelConfig) -> nn.TransformerEncoderLayer:
        return nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.nhead,
            dim_feedforward=config.d_model * 4, dropout=config.dropout,
            activation='gelu', batch_first=True, norm_first=True)

    @staticmethod
    def _head(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))

    @staticmethod
    def _create_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, max_len, d_model)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # The value head starts at exactly 0 for every input.
        nn.init.zeros_(self.value_head[3].weight)
        nn.init.zeros_(self.value_head[3].bias)

    # ------------------------------------------------------------------
    # Encoders
    # ------------------------------------------------------------------
    def _encode_card_level(self, frames: torch.Tensor) -> torch.Tensor:
        """(M, 32, 48) observations -> (M, 48, d_model) card tokens."""
        tokens = self.card_embed(frames.transpose(1, 2)) + self.card_pos_embed
        return self.card_out_norm(self.card_transformer(tokens))

    def _encode_temporal_level(self, frame_embeddings: torch.Tensor,
                               seq_lengths: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) frame summaries -> (B, d_model) context at the last real frame."""
        B, T, _ = frame_embeddings.shape
        device = frame_embeddings.device

        x = frame_embeddings + self.temporal_pos_embed[:, :T, :]
        padding_mask = torch.arange(T, device=device).unsqueeze(0) >= seq_lengths.unsqueeze(1)
        x = self.temporal_transformer(x, src_key_padding_mask=padding_mask)
        x = self.temporal_out_norm(x)

        return x[torch.arange(B, device=device), seq_lengths - 1]

    def _fuse_context(self, card_tokens: torch.Tensor, temporal_context: torch.Tensor) -> torch.Tensor:
        expanded = temporal_context.unsqueeze(1).expand(-1, card_tokens.size(1), -1)
        fused = self.context_fusion(torch.cat([card_tokens, expanded], dim=-1))
        return self.fusion_norm(card_tokens + fused)

    # ------------------------------------------------------------------
    # Heads
    # ------------------------------------------------------------------
    def _select_logits(self, last_obs: torch.Tensor, fused: torch.Tensor,
                       pooled: torch.Tensor) -> torch.Tensor:
        """Logits for actions 48/49: scores of the two candidate floor cards."""
        left_mask = last_obs[:, Enc.C_SELECT_LEFT, :]
        right_mask = last_obs[:, Enc.C_SELECT_RIGHT, :]

        card_scores = self.policy_head_select_scorer(fused).squeeze(-1)
        logits = torch.stack(
            [(card_scores * left_mask).sum(dim=1), (card_scores * right_mask).sum(dim=1)], dim=1)

        # Without both candidates marked there is nothing to score, use a pooled head.
        has_both = (left_mask.sum(dim=1) > 0) & (right_mask.sum(dim=1) > 0)
        fallback = self.policy_head_select_fallback(pooled)
        return torch.where(has_both.unsqueeze(1), logits, fallback.to(logits.dtype))

    @staticmethod
    def legal_action_mask(last_obs: torch.Tensor) -> torch.Tensor:
        """(B, 53) mask of the actions the network may put probability on.

        Derived from the observation alone: the phase channels pick the action
        range, and in the play phase only cards in the hand are allowed. Pass is
        always allowed in the play phase because the observation does not show
        pass tickets; the search restricts it to the truly legal cases.
        """
        B = last_obs.size(0)
        is_play = last_obs[:, Enc.C_PHASE_PLAY, 0] > 0.5
        is_select = last_obs[:, Enc.C_PHASE_SELECT, 0] > 0.5
        is_gostop = last_obs[:, Enc.C_PHASE_GOSTOP, 0] > 0.5

        mask = torch.zeros(B, NUM_ACTIONS, dtype=torch.bool, device=last_obs.device)
        mask[:, :NUM_CARDS] = (last_obs[:, Enc.C_MY_HAND, :] > 0.5) & is_play.unsqueeze(1)
        mask[:, 48:50] = is_select.unsqueeze(1)
        mask[:, 50:52] = is_gostop.unsqueeze(1)
        mask[:, 52] = is_play
        return mask

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, obs_sequence: torch.Tensor,
                seq_lengths: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if obs_sequence.dim() != 4:
            raise ValueError(
                f"expected (B, T, C, N) observations, got shape {tuple(obs_sequence.shape)}; "
                "use forward_single for a batch of single observations")
        B, T, C, N = obs_sequence.shape
        if T > self.max_seq_len:
            raise ValueError(f"sequence length {T} exceeds max_seq_len {self.max_seq_len}")
        device = obs_sequence.device

        if seq_lengths is None:
            seq_lengths = torch.full((B,), T, dtype=torch.long, device=device)
        seq_lengths = seq_lengths.long().clamp(min=1, max=T)
        batch_idx = torch.arange(B, device=device)
        last_idx = seq_lengths - 1

        # Level 1 on the real frames only; padded frames are never encoded.
        valid = torch.arange(T, device=device).unsqueeze(0) < seq_lengths.unsqueeze(1)   # (B, T)
        card_tokens = self._encode_card_level(obs_sequence[valid])                       # (M, 48, d)

        frame_embeddings = card_tokens.new_zeros(B, T, self.d_model)
        frame_embeddings[valid] = card_tokens.mean(dim=1)

        # Position of each sample's last frame inside the packed (M, ...) tensor.
        last_flat = torch.cumsum(seq_lengths, dim=0) - 1
        last_card_tokens = card_tokens[last_flat]                                        # (B, 48, d)
        last_obs = obs_sequence[batch_idx, last_idx]                                     # (B, 32, 48)

        # Level 2 and fusion.
        temporal_context = self._encode_temporal_level(frame_embeddings, seq_lengths)
        fused = self._fuse_context(last_card_tokens, temporal_context)
        pooled = fused.mean(dim=1)

        policy_logits = torch.cat([
            self.policy_head_play(fused).squeeze(-1),         # 0..47
            self._select_logits(last_obs, fused, pooled),     # 48, 49
            self.policy_head_gostop(pooled),                  # 50, 51
            self.policy_head_pass(pooled),                    # 52
        ], dim=1)
        policy_logits = policy_logits.masked_fill(~self.legal_action_mask(last_obs), MASK_VALUE)

        value = self.value_head(pooled)
        return policy_logits, value

    def forward_single(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate a batch of single observations (B, 32, 48) without history."""
        return self.forward(obs.unsqueeze(1))


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
def save_checkpoint(path: str, model: MatgoNet, **extra) -> None:
    """Save weights together with the architecture needed to rebuild the model."""
    torch.save({"model_config": asdict(model.config), "model_state": model.state_dict(), **extra}, path)


def load_checkpoint(path: str, device="cpu") -> Tuple[MatgoNet, dict]:
    """Rebuild a model from ``save_checkpoint`` output. Returns (model, extra fields)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(
            f"{path} is not a checkpoint written by save_checkpoint "
            "(expected keys 'model_config' and 'model_state')")
    model = MatgoNet(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    extra = {k: v for k, v in ckpt.items() if k not in ("model_config", "model_state")}
    return model, extra
