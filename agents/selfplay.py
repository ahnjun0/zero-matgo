"""Self-play data generation.

Games are played in a batch: on every step all unfinished games are searched
together, so the network evaluates one leaf per game in a single forward pass.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.encoder import ObservationEncoder
from envs.matgo_env import MatgoEnv
from agents.evaluators import history_tail
from agents.mcts.search import MCTSSearcher, outcome_value


@dataclass
class Trajectory:
    """Everything one player observed and decided in one game.

    ``frames[t]`` is that player's observation at their t-th decision. A training
    sample for step t uses ``frames[:t + 1]`` as input, so the input never contains
    an observation made by the opponent (which would show the opponent's hand).
    """
    frames: np.ndarray     # (n, 32, 48) float32
    policies: np.ndarray   # (n, 53) float32, MCTS visit distributions
    value: float           # outcome for this player, +-tanh(payout / scale) or 0

    def __len__(self) -> int:
        return len(self.frames)


@dataclass
class SelfPlayStats:
    games: int = 0
    decisive: int = 0
    total_payout: int = 0
    total_steps: int = 0

    def merge(self, other: "SelfPlayStats") -> None:
        self.games += other.games
        self.decisive += other.decisive
        self.total_payout += other.total_payout
        self.total_steps += other.total_steps

    def summary(self) -> str:
        if not self.games:
            return "no games"
        avg_payout = self.total_payout / self.decisive if self.decisive else 0.0
        return (f"{self.games} games, {self.decisive / self.games:.0%} decisive, "
                f"mean payout {avg_payout:.1f}, {self.total_steps / self.games:.1f} decisions/game")


def generate_selfplay_data(searcher: MCTSSearcher, num_games: int, max_seq_len: int,
                           seed: Optional[int] = None) -> Tuple[List[Trajectory], SelfPlayStats]:
    """Play ``num_games`` self-play games and return one trajectory per player per game.

    Moves are sampled in proportion to the root visit counts for the whole game
    (temperature 1), with Dirichlet noise on the root prior.
    """
    rng = np.random.default_rng(seed)
    envs = [MatgoEnv() for _ in range(num_games)]
    for env in envs:
        env.reset(seed=int(rng.integers(2 ** 31)))

    frames: List[Dict[int, list]] = [{0: [], 1: []} for _ in range(num_games)]
    policies: List[Dict[int, list]] = [{0: [], 1: []} for _ in range(num_games)]
    steps = [0] * num_games

    active = [g for g in range(num_games) if not envs[g].state.is_ended]
    while active:
        states = [envs[g].state for g in active]
        histories = []
        for g, state in zip(active, states):
            past = history_tail(frames[g][state.turn], max_seq_len)
            histories.append(np.stack(past) if past else None)

        results = searcher.search_batch(states, histories, add_noise=True)

        for g, state, result in zip(active, states, results):
            seat = state.turn
            frames[g][seat].append(ObservationEncoder.encode(state))
            policies[g][seat].append(result.policy)
            envs[g].step(result.sample_action(rng))
            steps[g] += 1

        active = [g for g in active if not envs[g].state.is_ended]

    trajectories: List[Trajectory] = []
    stats = SelfPlayStats()
    for g, env in enumerate(envs):
        final = env.state
        stats.games += 1
        stats.total_steps += steps[g]
        if final.winner is not None:
            stats.decisive += 1
            stats.total_payout += final.final_score
        for seat in (0, 1):
            if frames[g][seat]:
                trajectories.append(Trajectory(
                    frames=np.stack(frames[g][seat]).astype(np.float32),
                    policies=np.stack(policies[g][seat]).astype(np.float32),
                    value=outcome_value(final, seat, searcher.score_scale),
                ))
    return trajectories, stats
