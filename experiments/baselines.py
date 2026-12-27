"""Search-only experiments that need no trained network.

1. Baselines: the rule-based player and the search-only agent against random play.
2. Scaling: search-only agent against the rule-based player for a range of
   simulation budgets.
3. Sign ablation: the same search with the selection rule of the original code,
   which used each child's value from the child's own point of view.
4. Revealed cards: the same search told the opponent's hand (deck order still
   sampled), or told everything. References for what the hidden cards cost.

Every match uses paired deals (each deal twice, seats swapped) and a fixed seed.

    python experiments/baselines.py --deals 200 --out results/baselines.json
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.arena import play_match          # noqa: E402
from agents.factory import build_player      # noqa: E402
from agents.mcts.node import MCTSNode        # noqa: E402


def matchups(scaling_sims):
    runs = [
        dict(group="baseline", a="random", b="random", sims=0),
        dict(group="baseline", a="heuristic", b="random", sims=0),
        dict(group="baseline", a="mcts-score", b="random", sims=100),
        dict(group="baseline", a="mcts-score", b="heuristic", sims=100),
        dict(group="sign_ablation", a="mcts-score", b="random", sims=100, original_selection=True),
        dict(group="sign_ablation", a="mcts-score", b="heuristic", sims=100, original_selection=True),
    ]
    runs += [dict(group="scaling", a="mcts-score", b="heuristic", sims=s) for s in scaling_sims]
    # The same search told the opponent's hand, or the hand and the deck order.
    runs += [dict(group="revealed", a=a, b=b, sims=100)
             for a in ("mcts-oracle-hand", "mcts-oracle")
             for b in ("random", "heuristic", "mcts-score")]
    return runs


def run(job):
    spec, deals, seed = job
    correct_q_for = MCTSNode.q_for
    if spec.get("original_selection"):
        # Selection rule of the original code: Q of a child is used as stored,
        # without converting it to the point of view of the player who chooses.
        MCTSNode.q_for = lambda self, player: self.q_value
    try:
        a = build_player(spec["a"], sims=spec["sims"], seed=seed)
        b = build_player(spec["b"], sims=spec["sims"], seed=seed + 1)
        start = time.time()
        result = play_match(a, b, deals, seed=seed)
        lo, hi = result.win_rate_ci()
        return dict(
            spec, a_name=a.name, b_name=b.name, deals=deals, games=result.games,
            wins=result.wins, losses=result.losses, draws=result.draws,
            win_rate=round(result.win_rate, 4), win_rate_ci95=[round(lo, 4), round(hi, 4)],
            mean_payout_margin=round(result.mean_margin, 3), seed=seed,
            seconds=round(time.time() - start, 1))
    finally:
        MCTSNode.q_for = correct_q_for


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deals", type=int, default=200, help="deals per match; each is played twice")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scaling-sims", type=int, nargs="+", default=[10, 25, 50, 100, 200, 400])
    parser.add_argument("--processes", type=int, default=3)
    parser.add_argument("--out", type=str, default="results/baselines.json")
    args = parser.parse_args()

    jobs = [(spec, args.deals, args.seed) for spec in matchups(args.scaling_sims)]
    # One fresh process per match keeps the ablation's patched selection rule isolated.
    with mp.get_context("spawn").Pool(args.processes, maxtasksperchild=1) as pool:
        results = []
        for res in pool.imap(run, jobs):
            tag = " [original selection rule]" if res.get("original_selection") else ""
            print(f"{res['group']:>14}: {res['a_name']}{tag} vs {res['b_name']}: "
                  f"{res['wins']}W {res['losses']}L {res['draws']}D, win rate {res['win_rate']:.1%} "
                  f"(95% CI {res['win_rate_ci95'][0]:.1%}-{res['win_rate_ci95'][1]:.1%}), "
                  f"margin {res['mean_payout_margin']:+.2f}", flush=True)
            results.append(res)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
