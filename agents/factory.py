"""Builds players from command-line style names."""
import random
from typing import Optional

import numpy as np
import torch

from agents.evaluators import NetworkEvaluator, ScoreDiffEvaluator
from agents.mcts.search import MCTSSearcher
from agents.networks.model import MatgoNet, ModelConfig, load_checkpoint
from agents.player import (
    BasePlayer, HeuristicPlayer, HumanPlayer, MCTSPlayer, RandomPlayer, RandomStopPlayer,
)

AGENT_KINDS = ("random", "random-stop", "heuristic", "mcts-score", "mcts-oracle-hand", "mcts-oracle",
               "mcts-net", "human")

AGENT_HELP = (
    "random: uniform legal move | random-stop: random, always stops | "
    "heuristic: greedy rule-based | mcts-score: determinized MCTS with a hand-written "
    "score-difference evaluator (no learning) | mcts-oracle-hand, mcts-oracle: the same search told "
    "the opponent's hand, or the hand and the deck order (both cheat; references for experiments) | "
    "mcts-net: determinized MCTS guided by the "
    "network (randomly initialized unless --checkpoint is given) | human: terminal input"
)

UNTRAINED_NOTICE = (
    "NOTE: no checkpoint given, so mcts-net uses a randomly initialized network. "
    "This checks that the pipeline runs. It says nothing about trained playing strength."
)


def select_device(name: str = "auto") -> torch.device:
    """'auto' picks CUDA, then Apple MPS, then CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def checkpoint_model_config(path: str) -> ModelConfig:
    """Architecture stored in a checkpoint, e.g. to build an untrained network of the same size."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ModelConfig(**ckpt["model_config"])


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_player(kind: str, sims: int = 200, c_puct: float = 1.0,
                 checkpoint: Optional[str] = None, device="cpu",
                 seed: Optional[int] = None, model_config: Optional[ModelConfig] = None,
                 quiet: bool = False) -> BasePlayer:
    if kind == "random":
        return RandomPlayer(seed=seed)
    if kind == "random-stop":
        return RandomStopPlayer(seed=seed)
    if kind == "heuristic":
        return HeuristicPlayer()
    if kind == "human":
        return HumanPlayer()
    if kind == "mcts-score":
        searcher = MCTSSearcher(ScoreDiffEvaluator(), simulations=sims, c_puct=c_puct, seed=seed)
        return MCTSPlayer(searcher, name=f"mcts-score({sims})")
    if kind in ("mcts-oracle", "mcts-oracle-hand"):
        searcher = MCTSSearcher(ScoreDiffEvaluator(), simulations=sims, c_puct=c_puct, seed=seed,
                                reveal="all" if kind == "mcts-oracle" else "hand")
        return MCTSPlayer(searcher, name=f"{kind}({sims})")
    if kind == "mcts-net":
        if checkpoint:
            model, _ = load_checkpoint(checkpoint, device=device)
            name = f"mcts-net({sims})"
        else:
            if not quiet:
                print(UNTRAINED_NOTICE)
            model = MatgoNet(model_config)
            name = f"mcts-net-untrained({sims})"
        searcher = MCTSSearcher(NetworkEvaluator(model, device), simulations=sims, c_puct=c_puct, seed=seed)
        return MCTSPlayer(searcher, name=name, max_history=model.max_seq_len - 1)
    raise ValueError(f"unknown agent '{kind}', expected one of {AGENT_KINDS}")
