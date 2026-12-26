"""Head-to-head evaluation with paired deals.

Matgo has a large luck component, so a match plays every deal twice with the seats
swapped. Both games of a pair use the same shuffle and the same starting seat, which
removes most of the variance that comes from one side being dealt better cards.
"""
import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from envs.matgo_env import MatgoEnv
from agents.player import BasePlayer


@dataclass
class GameRecord:
    winner: Optional[int]   # seat index, None for a draw
    payout: int             # payout to the winner, 0 for a draw
    steps: int


@dataclass
class MatchResult:
    name_a: str
    name_b: str
    wins: int = 0
    losses: int = 0
    draws: int = 0
    margins: List[int] = field(default_factory=list)  # signed payout per game, from A's side

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def mean_margin(self) -> float:
        return sum(self.margins) / len(self.margins) if self.margins else 0.0

    def win_rate_ci(self, z: float = 1.96) -> Tuple[float, float]:
        """Wilson score interval for the share of games A wins (draws count as not won).

        Games of a pair share a deal, so they are not independent and the interval is
        only approximate.
        """
        return wilson_interval(self.wins, self.games, z)

    def summary(self) -> str:
        lo, hi = self.win_rate_ci()
        return (f"{self.name_a} vs {self.name_b}: {self.wins}W {self.losses}L {self.draws}D "
                f"in {self.games} games | win rate {self.win_rate:.1%} "
                f"(95% CI {lo:.1%}-{hi:.1%}) | mean payout margin {self.mean_margin:+.2f}")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def play_game(players: Sequence[BasePlayer], seed: Optional[int] = None,
              env: Optional[MatgoEnv] = None,
              on_step: Optional[Callable] = None) -> GameRecord:
    """Play one game; ``players[i]`` controls seat ``i``."""
    env = env or MatgoEnv()
    env.reset(seed=seed)
    for p in players:
        p.reset()

    steps = 0
    reward = 0
    done = env.state.is_ended
    while not done:
        seat = env.state.turn
        action = players[seat].act(env.state)
        _, reward, done, _, info = env.step(action)
        steps += 1
        if on_step is not None:
            on_step(env, seat, action, info)

    return GameRecord(winner=env.state.winner, payout=env.state.final_score, steps=steps)


def play_match(player_a: BasePlayer, player_b: BasePlayer, num_deals: int, seed: int = 0,
               swap_seats: bool = True,
               progress: Optional[Callable[[int, "MatchResult"], None]] = None) -> MatchResult:
    """Play ``num_deals`` deals, each twice with swapped seats when ``swap_seats`` is set."""
    result = MatchResult(player_a.name, player_b.name)
    env = MatgoEnv()

    for deal in range(num_deals):
        deal_seed = seed + deal
        for a_seat in ((0, 1) if swap_seats else (0,)):
            seats = [player_a, player_b] if a_seat == 0 else [player_b, player_a]
            record = play_game(seats, seed=deal_seed, env=env)
            if record.winner is None:
                result.draws += 1
                result.margins.append(0)
            elif record.winner == a_seat:
                result.wins += 1
                result.margins.append(record.payout)
            else:
                result.losses += 1
                result.margins.append(-record.payout)
        if progress is not None:
            progress(deal + 1, result)

    return result
