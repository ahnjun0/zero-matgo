"""Self-play training loop.

Each iteration plays a batch of self-play games with the current network, adds
them to a replay buffer, trains on the buffer, and optionally measures playing
strength against a fixed baseline.

    python train.py --preset smoke        # a few seconds: checks that the whole loop runs
    python train.py --preset small        # small model, laptop scale
    python train.py --preset full         # hyperparameters of the original GPU runs
"""
import argparse
import csv
import json
import logging
import os
import time
from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from agents.arena import play_match
from agents.evaluators import NetworkEvaluator, pad_sequences
from agents.factory import build_player, seed_everything, select_device
from agents.mcts.search import MCTSSearcher
from agents.networks.model import MatgoNet, ModelConfig, load_checkpoint, save_checkpoint
from agents.player import MCTSPlayer
from agents.selfplay import SelfPlayStats, Trajectory, generate_selfplay_data

logger = logging.getLogger("zero_matgo.train")


@dataclass
class TrainConfig:
    # Loop
    iterations: int = 200
    games_per_iter: int = 500
    workers: int = 0             # self-play processes; 0 runs self-play in this process
    seed: int = 0

    # Search
    simulations: int = 1600
    c_puct: float = 1.0
    dirichlet_alpha: float = 0.15
    dirichlet_epsilon: float = 0.15
    score_scale: float = 20.0    # value target = tanh(payout / score_scale)

    # Optimization
    batch_size: int = 512
    epochs: int = 3
    lr: float = 1e-4
    lr_min: float = 1e-5
    lr_restart_period: int = 50  # iterations per cosine cycle
    weight_decay: float = 1e-4
    lambda_policy: float = 1.0
    lambda_value: float = 3.0
    buffer_size: int = 50_000    # training samples kept
    history_dropout: float = 0.5  # share of samples trained without history, see README

    # Model
    d_model: int = 256
    nhead: int = 4
    card_layers: int = 6
    temporal_layers: int = 3
    max_seq_len: int = 32
    dropout: float = 0.1

    # Evaluation and output
    eval_every: int = 10
    eval_deals: int = 50
    eval_sims: int = 100
    eval_opponent: str = "heuristic"
    checkpoint_every: int = 10
    run_dir: str = "runs/default"
    device: str = "auto"
    resume: Optional[str] = None


PRESETS = {
    # Pipeline check: finishes in a few seconds on a laptop CPU. Too small to learn the game.
    "smoke": dict(iterations=2, games_per_iter=8, simulations=16, batch_size=32, epochs=2,
                  d_model=64, card_layers=2, temporal_layers=1, eval_every=1, eval_deals=4,
                  eval_sims=16, checkpoint_every=1, run_dir="runs/smoke"),
    # Laptop scale.
    "small": dict(iterations=30, games_per_iter=64, simulations=64, batch_size=128, epochs=2,
                  d_model=128, card_layers=3, temporal_layers=2, eval_every=5, eval_deals=40,
                  eval_sims=64, checkpoint_every=5, run_dir="runs/small"),
    # Settings of the original GPU runs (train.py in the private history), 16 workers.
    "full": dict(workers=16, run_dir="runs/full"),
}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
class ReplayBuffer:
    """Keeps the most recent trajectories, up to ``capacity`` training samples."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.trajectories: deque = deque()
        self.num_samples = 0

    def extend(self, trajectories: List[Trajectory]) -> None:
        for traj in trajectories:
            self.trajectories.append(traj)
            self.num_samples += len(traj)
        while self.num_samples > self.capacity and len(self.trajectories) > 1:
            self.num_samples -= len(self.trajectories.popleft())

    def __len__(self) -> int:
        return self.num_samples


class SelfPlayDataset(Dataset):
    """One sample per decision: the player's observations up to that decision.

    With probability ``history_dropout`` only the current observation is used.
    The search evaluates leaves without history, so the network has to be trained
    on such inputs as well.
    """

    def __init__(self, trajectories: List[Trajectory], max_seq_len: int,
                 history_dropout: float = 0.0, seed: Optional[int] = None):
        self.trajectories = trajectories
        self.max_seq_len = max_seq_len
        self.history_dropout = history_dropout
        self.rng = np.random.default_rng(seed)
        self.index = [(i, t) for i, traj in enumerate(trajectories) for t in range(len(traj))]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx):
        traj_idx, t = self.index[idx]
        traj = self.trajectories[traj_idx]
        start = max(0, t + 1 - self.max_seq_len)
        if self.history_dropout > 0 and self.rng.random() < self.history_dropout:
            start = t
        return traj.frames[start:t + 1], traj.policies[t], traj.value


def collate(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sequences, policies, values = zip(*batch)
    obs, lengths = pad_sequences(sequences)
    return (torch.from_numpy(obs), torch.from_numpy(lengths),
            torch.from_numpy(np.stack(policies)),
            torch.tensor(values, dtype=torch.float32).unsqueeze(1))


def compute_loss(model: MatgoNet, batch, lambda_policy: float, lambda_value: float):
    """Cross-entropy to the MCTS visit distribution plus MSE to the game outcome."""
    obs, lengths, target_pi, target_v = batch
    logits, value = model(obs, lengths)
    # Illegal actions carry MASK_VALUE logits and zero target mass, so they drop out.
    loss_pi = -(target_pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    loss_v = F.mse_loss(value, target_v)
    return lambda_policy * loss_pi + lambda_value * loss_v, loss_pi, loss_v


# ----------------------------------------------------------------------
# Self-play
# ----------------------------------------------------------------------
def make_searcher(model: MatgoNet, cfg: TrainConfig, device, seed: int) -> MCTSSearcher:
    return MCTSSearcher(
        NetworkEvaluator(model, device), simulations=cfg.simulations, c_puct=cfg.c_puct,
        dirichlet_alpha=cfg.dirichlet_alpha, dirichlet_epsilon=cfg.dirichlet_epsilon,
        score_scale=cfg.score_scale, seed=seed)


def selfplay_worker(model_config: dict, state_dict: dict, cfg_dict: dict, num_games: int,
                    device: str, seed: int, queue) -> None:
    """Runs in a separate process: rebuild the model, play, send the data back."""
    try:
        torch.set_num_threads(1)
        cfg = TrainConfig(**cfg_dict)
        model = MatgoNet(ModelConfig(**model_config))
        model.load_state_dict(state_dict)
        searcher = make_searcher(model, cfg, device, seed)
        queue.put(generate_selfplay_data(searcher, num_games, cfg.max_seq_len, seed=seed))
    except Exception as exc:  # report instead of leaving the parent waiting forever
        import traceback
        traceback.print_exc()
        queue.put(exc)


def run_selfplay(model: MatgoNet, cfg: TrainConfig, device: torch.device,
                 seed: int) -> Tuple[List[Trajectory], SelfPlayStats]:
    if cfg.workers <= 0:
        model.eval()
        searcher = make_searcher(model, cfg, device, seed)
        return generate_selfplay_data(searcher, cfg.games_per_iter, cfg.max_seq_len, seed=seed)

    # Workers share a CUDA device; on MPS or CPU they run on the CPU.
    worker_device = "cuda" if device.type == "cuda" else "cpu"
    state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    processes = []
    for i in range(cfg.workers):
        n_games = cfg.games_per_iter // cfg.workers + (1 if i < cfg.games_per_iter % cfg.workers else 0)
        if n_games == 0:
            continue
        p = ctx.Process(target=selfplay_worker, args=(
            asdict(model.config), state_dict, asdict(cfg), n_games, worker_device, seed + i, queue))
        p.start()
        processes.append(p)

    trajectories: List[Trajectory] = []
    stats = SelfPlayStats()
    for _ in processes:
        result = queue.get()
        if isinstance(result, Exception):
            for p in processes:
                p.terminate()
            raise RuntimeError("self-play worker failed") from result
        trajectories.extend(result[0])
        stats.merge(result[1])
    for p in processes:
        p.join()
    return trajectories, stats


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def train_on_buffer(model: MatgoNet, optimizer, buffer: ReplayBuffer, cfg: TrainConfig,
                    device: torch.device, seed: int) -> Tuple[float, float, float]:
    model.train()
    dataset = SelfPlayDataset(list(buffer.trajectories), cfg.max_seq_len, cfg.history_dropout, seed=seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate,
                        generator=generator, drop_last=len(dataset) > cfg.batch_size)

    sums = np.zeros(3)
    batches = 0
    for _ in range(cfg.epochs):
        for batch in loader:
            batch = tuple(t.to(device) for t in batch)
            loss, loss_pi, loss_v = compute_loss(model, batch, cfg.lambda_policy, cfg.lambda_value)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums += (loss.item(), loss_pi.item(), loss_v.item())
            batches += 1
    model.eval()
    return tuple(sums / max(batches, 1))


def evaluate_strength(model: MatgoNet, cfg: TrainConfig, device: torch.device, seed: int):
    """Greedy network-guided MCTS against the fixed baseline, on paired deals."""
    searcher = MCTSSearcher(NetworkEvaluator(model, device), simulations=cfg.eval_sims,
                            c_puct=cfg.c_puct, score_scale=cfg.score_scale, seed=seed)
    agent = MCTSPlayer(searcher, name="mcts-net", max_history=cfg.max_seq_len - 1)
    opponent = build_player(cfg.eval_opponent, sims=cfg.eval_sims, seed=seed + 1)
    return play_match(agent, opponent, cfg.eval_deals, seed=10_000)  # same deals every time


def train(cfg: TrainConfig) -> None:
    os.makedirs(cfg.run_dir, exist_ok=True)
    setup_logging(os.path.join(cfg.run_dir, "train.log"))
    seed_everything(cfg.seed)
    device = select_device(cfg.device)

    with open(os.path.join(cfg.run_dir, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    logger.info("device: %s | config: %s", device, json.dumps(asdict(cfg)))

    start_iter = 0
    if cfg.resume:
        model, extra = load_checkpoint(cfg.resume, device=device)
        start_iter = int(extra.get("iteration", 0))
        logger.info("resumed from %s at iteration %d", cfg.resume, start_iter)
    else:
        model = MatgoNet(ModelConfig(
            d_model=cfg.d_model, nhead=cfg.nhead, card_layers=cfg.card_layers,
            temporal_layers=cfg.temporal_layers, max_seq_len=cfg.max_seq_len,
            dropout=cfg.dropout)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("model: %s | %.2fM parameters", asdict(model.config), n_params / 1e6)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg.lr_restart_period, T_mult=1, eta_min=cfg.lr_min)
    buffer = ReplayBuffer(cfg.buffer_size)

    metrics_path = os.path.join(cfg.run_dir, "metrics.csv")
    columns = ["iteration", "games_total", "samples", "buffer", "loss", "loss_policy", "loss_value",
               "lr", "selfplay_decisive", "selfplay_mean_payout", "selfplay_decisions",
               "selfplay_sec", "train_sec", "eval_win_rate", "eval_wins", "eval_losses",
               "eval_draws", "eval_margin"]
    if not os.path.exists(metrics_path) or not cfg.resume:
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(columns)

    def write_row(row: dict) -> None:
        with open(metrics_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=columns, restval="").writerow(row)

    def eval_fields(result) -> dict:
        return dict(eval_win_rate=f"{result.win_rate:.4f}", eval_wins=result.wins,
                    eval_losses=result.losses, eval_draws=result.draws,
                    eval_margin=f"{result.mean_margin:.3f}")

    best_win_rate = -1.0
    if cfg.eval_every and not cfg.resume:
        # Strength of the randomly initialized network, as the reference point of the curve.
        result = evaluate_strength(model, cfg, device, cfg.seed)
        logger.info("[0/%d] eval (untrained): %s", cfg.iterations, result.summary())
        write_row({"iteration": 0, "games_total": 0, **eval_fields(result)})

    for iteration in range(start_iter + 1, cfg.iterations + 1):
        iter_seed = cfg.seed * 100_003 + iteration * 1_009

        t0 = time.time()
        trajectories, stats = run_selfplay(model, cfg, device, iter_seed)
        selfplay_sec = time.time() - t0
        buffer.extend(trajectories)
        new_samples = sum(len(t) for t in trajectories)
        logger.info("[%d/%d] self-play: %s | %d samples in %.1fs | buffer %d",
                    iteration, cfg.iterations, stats.summary(), new_samples, selfplay_sec, len(buffer))

        t0 = time.time()
        loss, loss_pi, loss_v = train_on_buffer(model, optimizer, buffer, cfg, device, iter_seed)
        train_sec = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        logger.info("[%d/%d] train: loss %.4f (policy %.4f, value %.4f) | lr %.2e | %.1fs",
                    iteration, cfg.iterations, loss, loss_pi, loss_v, lr, train_sec)

        row = {
            "iteration": iteration, "games_total": iteration * cfg.games_per_iter,
            "samples": new_samples, "buffer": len(buffer),
            "loss": f"{loss:.5f}", "loss_policy": f"{loss_pi:.5f}", "loss_value": f"{loss_v:.5f}",
            "lr": f"{lr:.3e}",
            "selfplay_decisive": f"{stats.decisive / max(stats.games, 1):.4f}",
            "selfplay_mean_payout": f"{stats.total_payout / max(stats.decisive, 1):.3f}",
            "selfplay_decisions": f"{stats.total_steps / max(stats.games, 1):.2f}",
            "selfplay_sec": f"{selfplay_sec:.1f}", "train_sec": f"{train_sec:.1f}",
        }

        save_checkpoint(os.path.join(cfg.run_dir, "latest.pt"), model, iteration=iteration)
        if cfg.checkpoint_every and iteration % cfg.checkpoint_every == 0:
            save_checkpoint(os.path.join(cfg.run_dir, f"iter_{iteration:04d}.pt"), model, iteration=iteration)

        if cfg.eval_every and iteration % cfg.eval_every == 0:
            result = evaluate_strength(model, cfg, device, iter_seed)
            logger.info("[%d/%d] eval: %s", iteration, cfg.iterations, result.summary())
            row.update(eval_fields(result))
            if result.win_rate > best_win_rate:
                best_win_rate = result.win_rate
                save_checkpoint(os.path.join(cfg.run_dir, "best.pt"), model, iteration=iteration,
                                eval_win_rate=result.win_rate)

        write_row(row)

    logger.info("done. checkpoints and metrics are in %s", cfg.run_dir)


def setup_logging(log_file: str) -> None:
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(log_file), logging.StreamHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)


def parse_args(argv=None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), default=None,
                        help="start from a named configuration; other flags override it")
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.name == "resume":
            parser.add_argument(flag, type=str, default=None, help="checkpoint to continue from")
        else:
            parser.add_argument(flag, type=type(f.default), default=None, help=f"default: {f.default}")
    args = vars(parser.parse_args(argv))

    values = dict(PRESETS.get(args.pop("preset") or "", {}))
    values.update({k: v for k, v in args.items() if v is not None})
    return TrainConfig(**values)


if __name__ == "__main__":
    train(parse_args())
