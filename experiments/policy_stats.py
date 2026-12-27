"""What a trained policy head does on its own, without search.

Plays the most probable legal move of the policy head against random play and
reports how often it plays a capturing card when it has the choice, i.e. when the
hand holds at least one card that matches the floor and one that does not, and how
often it stops at a go/stop decision.

    python experiments/policy_stats.py --checkpoint runs/small/latest.pt --games 600
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.consts import ACTION_STOP                          # noqa: E402
from core.encoder import ObservationEncoder                 # noqa: E402
from core.engine import MatgoEngine                          # noqa: E402
from core.game_state import GamePhase                        # noqa: E402
from envs.matgo_env import MatgoEnv                          # noqa: E402
from agents.evaluators import NetworkEvaluator, history_tail  # noqa: E402
from agents.factory import checkpoint_model_config           # noqa: E402
from agents.networks.model import MatgoNet, load_checkpoint  # noqa: E402
from agents.player import RandomPlayer                       # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="omit to measure a randomly initialized network")
    parser.add_argument("--like", type=str, default=None,
                        help="without --checkpoint: build the untrained network with this checkpoint's architecture")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=str, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)[0]
    else:
        model = MatgoNet(checkpoint_model_config(args.like) if args.like else None)
    evaluator = NetworkEvaluator(model)
    engine = MatgoEngine()
    opponent = RandomPlayer(seed=args.seed)

    choices = captures = 0
    go_stop = stops = 0
    prior_mass = uniform = 0.0
    wins = losses = draws = 0

    for g in range(args.games):
        env = MatgoEnv()
        env.reset(seed=args.seed + g)
        agent_seat = g % 2
        history = []
        while not env.state.is_ended:
            state = env.state
            if state.turn != agent_seat:
                env.step(opponent.act(state))
                continue

            legal = engine.legal_actions(state)
            past = history_tail(history, model.max_seq_len)
            hist = np.stack(past) if past else None
            logits, _ = evaluator.evaluate([state], [hist])
            probs = np.exp(logits[0, legal] - logits[0, legal].max())
            probs /= probs.sum()
            action = legal[int(np.argmax(probs))]

            if state.phase == GamePhase.PLAY_CARD:
                floor_months = {c.month for c in state.floor}
                hand = {c.id: c for c in state.players[state.turn].hand if not c.is_dummy}
                capturing = [a for a in legal if a in hand and hand[a].month in floor_months]
                other = [a for a in legal if a in hand and hand[a].month not in floor_months]
                if capturing and other:
                    choices += 1
                    captures += action in capturing
                    prior_mass += float(sum(probs[legal.index(a)] for a in capturing))
                    uniform += len(capturing) / (len(capturing) + len(other))

            if state.phase == GamePhase.GO_STOP:
                go_stop += 1
                stops += action == ACTION_STOP

            history.append(ObservationEncoder.encode(state))
            env.step(action)

        winner = env.state.winner
        if winner is None:
            draws += 1
        elif winner == agent_seat:
            wins += 1
        else:
            losses += 1

    result = {
        "checkpoint": args.checkpoint or "randomly initialized",
        "games": args.games,
        "policy_only_vs_random": {"wins": wins, "losses": losses, "draws": draws,
                                  "win_rate": round(wins / args.games, 4)},
        "decisions_with_a_choice": choices,
        "plays_capturing_card": round(captures / max(choices, 1), 4),
        "policy_mass_on_capturing_cards": round(prior_mass / max(choices, 1), 4),
        "uniform_random_baseline": round(uniform / max(choices, 1), 4),
        "go_stop_decisions": go_stop,
        "calls_stop": round(stops / max(go_stop, 1), 4),
    }
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
