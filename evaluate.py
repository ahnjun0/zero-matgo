"""Compare two agents on paired deals.

Every deal is played twice with the seats swapped, and both games use the same
shuffle, so neither agent benefits from being dealt better cards.

    python evaluate.py --a mcts-score --b heuristic --deals 200 --sims 100
    python evaluate.py --a mcts-net --checkpoint runs/small/best.pt --b heuristic --deals 100
"""
import argparse
import json
import time

from agents.arena import play_match
from agents.factory import (
    AGENT_HELP, AGENT_KINDS, build_player, checkpoint_model_config, seed_everything, select_device,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="agents: " + AGENT_HELP)
    agents = [k for k in AGENT_KINDS if k != "human"]
    parser.add_argument("--a", choices=agents, default="mcts-score", help="agent under test")
    parser.add_argument("--b", choices=agents, default="heuristic", help="opponent")
    parser.add_argument("--deals", type=int, default=100, help="number of deals; each is played twice")
    parser.add_argument("--sims", type=int, default=100, help="MCTS simulations per move for agent a")
    parser.add_argument("--sims-b", type=int, default=None, help="simulations for agent b (default: --sims)")
    parser.add_argument("--c-puct", type=float, default=1.0)
    parser.add_argument("--checkpoint", type=str, default=None, help="weights for agent a if it is mcts-net")
    parser.add_argument("--checkpoint-b", type=str, default=None, help="weights for agent b if it is mcts-net")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=str, default=None, help="write the result to this file")
    args = parser.parse_args(argv)

    seed_everything(args.seed)
    device = select_device(args.device)
    # An mcts-net agent without a checkpoint is untrained. When the other side has a
    # checkpoint, the untrained network is built with the same architecture.
    config_a = checkpoint_model_config(args.checkpoint) if args.checkpoint else None
    config_b = checkpoint_model_config(args.checkpoint_b) if args.checkpoint_b else None
    a = build_player(args.a, sims=args.sims, c_puct=args.c_puct, checkpoint=args.checkpoint,
                     device=device, seed=args.seed, model_config=config_b)
    b = build_player(args.b, sims=args.sims_b or args.sims, c_puct=args.c_puct,
                     checkpoint=args.checkpoint_b, device=device, seed=args.seed + 1,
                     model_config=config_a)
    if a.name == b.name:
        a.name, b.name = a.name + "[a]", b.name + "[b]"

    def progress(done, result):
        if done % max(1, args.deals // 10) == 0:
            print(f"  {done}/{args.deals} deals: {result.wins}W {result.losses}L {result.draws}D", flush=True)

    start = time.time()
    result = play_match(a, b, args.deals, seed=args.seed, progress=progress)
    elapsed = time.time() - start

    print(result.summary())
    print(f"{result.games} games in {elapsed:.1f}s ({elapsed / result.games:.2f}s per game)")

    if args.json:
        lo, hi = result.win_rate_ci()
        with open(args.json, "w") as f:
            json.dump({
                "a": a.name, "b": b.name, "deals": args.deals, "games": result.games,
                "wins": result.wins, "losses": result.losses, "draws": result.draws,
                "win_rate": result.win_rate, "win_rate_ci95": [lo, hi],
                "mean_payout_margin": result.mean_margin, "seed": args.seed,
                "sims_a": args.sims, "sims_b": args.sims_b or args.sims, "seconds": elapsed,
            }, f, indent=2)


if __name__ == "__main__":
    main()
