"""Play or watch games between any two agents. Needs no trained weights.

    python play.py                                   # mcts-score vs heuristic, 10 games
    python play.py --p0 human --p1 mcts-score        # play against the search yourself
    python play.py --p0 mcts-net --p1 random --verbose --games 1
    python play.py --p0 mcts-net --checkpoint runs/small/best.pt --p1 heuristic
"""
import argparse

from core.card import FULL_DECK, card_label
from core.consts import ACTION_GO, ACTION_PASS, ACTION_SELECT_LEFT, ACTION_SELECT_RIGHT, ACTION_STOP
from agents.arena import play_game
from agents.factory import AGENT_HELP, AGENT_KINDS, build_player, seed_everything, select_device


def describe_action(action: int) -> str:
    if action < 48:
        return f"plays {card_label(FULL_DECK[action])}"
    return {
        ACTION_SELECT_LEFT: "takes the lower-id floor card",
        ACTION_SELECT_RIGHT: "takes the higher-id floor card",
        ACTION_GO: "calls GO",
        ACTION_STOP: "calls STOP",
        ACTION_PASS: "passes (deck flip only)",
    }[action]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="agents: " + AGENT_HELP)
    parser.add_argument("--p0", choices=AGENT_KINDS, default="mcts-score", help="agent in seat 0")
    parser.add_argument("--p1", choices=AGENT_KINDS, default="heuristic", help="agent in seat 1")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--sims", type=int, default=200, help="MCTS simulations per move")
    parser.add_argument("--c-puct", type=float, default=1.0)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="trained weights for mcts-net (omit to use a randomly initialized network)")
    parser.add_argument("--device", type=str, default="cpu", help="cpu, cuda, mps or auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true", help="print every move")
    args = parser.parse_args(argv)

    seed_everything(args.seed)
    device = select_device(args.device)
    kinds = [args.p0, args.p1]
    players = [
        build_player(kind, sims=args.sims, c_puct=args.c_puct, checkpoint=args.checkpoint,
                     device=device, seed=args.seed + seat)
        for seat, kind in enumerate(kinds)
    ]
    verbose = args.verbose or "human" in kinds

    def on_step(env, seat, action, info):
        if verbose:
            note = f"  [{info['info']}]" if info.get("info") else ""
            print(f"  seat {seat} ({players[seat].name}) {describe_action(action)}{note}")

    wins = [0, 0]
    draws = 0
    margin = 0
    print(f"seat 0: {players[0].name} | seat 1: {players[1].name} | {args.games} games | seed {args.seed}")
    for g in range(args.games):
        if verbose:
            print(f"\n--- game {g + 1} ---")
        record = play_game(players, seed=args.seed + g, on_step=on_step)
        if record.winner is None:
            draws += 1
            outcome = "draw (nagari)"
        else:
            wins[record.winner] += 1
            margin += record.payout if record.winner == 0 else -record.payout
            outcome = f"seat {record.winner} ({players[record.winner].name}) wins {record.payout} points"
        print(f"game {g + 1:>3}: {outcome} after {record.steps} decisions")

    print(f"\nseat 0 {players[0].name}: {wins[0]} wins | seat 1 {players[1].name}: {wins[1]} wins | "
          f"draws: {draws} | mean payout margin for seat 0: {margin / args.games:+.2f}")
    print("Seats are not swapped here. For a controlled comparison use evaluate.py.")


if __name__ == "__main__":
    main()
