"""Match bookkeeping, paired deals and the command-line entry points."""
import json

import pytest

from core.game_state import GameState
from agents.arena import play_game, play_match, wilson_interval
from agents.factory import AGENT_KINDS, build_player
from agents.player import BasePlayer, HeuristicPlayer, RandomPlayer
import evaluate
import play


class RecordingPlayer(BasePlayer):
    """Random player that remembers the first state it was shown in each game."""

    def __init__(self, name, seed):
        self.name = name
        self.inner = RandomPlayer(seed=seed)
        self.first_hands = []
        self._seen = False

    def reset(self):
        self._seen = False

    def act(self, state: GameState) -> int:
        if not self._seen:
            self._seen = True
            self.first_hands.append((state.turn, tuple(sorted(c.id for c in state.players[state.turn].hand))))
        return self.inner.act(state)


def test_match_counts_add_up():
    result = play_match(HeuristicPlayer(), RandomPlayer(seed=0), num_deals=15, seed=0)
    assert result.games == 30
    assert result.wins + result.losses + result.draws == 30
    assert len(result.margins) == 30
    assert sum(m > 0 for m in result.margins) == result.wins
    assert sum(m < 0 for m in result.margins) == result.losses
    lo, hi = result.win_rate_ci()
    assert 0 <= lo <= result.win_rate <= hi <= 1


def test_paired_deals_swap_seats_on_the_same_cards():
    a, b = RecordingPlayer("a", 0), RecordingPlayer("b", 1)
    play_match(a, b, num_deals=6, seed=42)

    # Each deal: game 1 has a in seat 0, game 2 has a in seat 1, on the same shuffle.
    assert len(a.first_hands) == len(b.first_hands) == 12
    for deal in range(6):
        (seat_a1, hand_a1), (seat_a2, hand_a2) = a.first_hands[2 * deal], a.first_hands[2 * deal + 1]
        (seat_b1, hand_b1), (seat_b2, hand_b2) = b.first_hands[2 * deal], b.first_hands[2 * deal + 1]
        assert (seat_a1, seat_a2) == (0, 1) and (seat_b1, seat_b2) == (1, 0)
        # A player's hand is untouched until its own first move, so the first state
        # it sees shows the hand it was dealt. Swapping seats swaps the hands.
        assert len(hand_a1) == len(hand_b1) == 10
        assert hand_a1 == hand_b2, "seat 0 gets the same cards in both games of a pair"
        assert hand_b1 == hand_a2, "seat 1 gets the same cards in both games of a pair"
        assert not set(hand_a1) & set(hand_b1)

    # Different deals differ.
    assert len({a.first_hands[2 * d][1] for d in range(6)}) == 6


def test_play_game_is_reproducible():
    records = [play_game([RandomPlayer(seed=1), RandomPlayer(seed=2)], seed=5) for _ in range(2)]
    assert records[0] == records[1]


def test_wilson_interval_basic_properties():
    assert wilson_interval(0, 0) == (0.0, 1.0)
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.2
    lo, hi = wilson_interval(100, 100)
    assert hi == pytest.approx(1.0) and lo > 0.95


@pytest.mark.parametrize("kind", [k for k in AGENT_KINDS if k != "human"])
def test_every_agent_kind_plays_a_full_game(kind):
    """All agents run without trained weights, including the network-guided search."""
    agent = build_player(kind, sims=8, seed=0, quiet=True)
    record = play_game([agent, RandomPlayer(seed=3)], seed=0)
    assert record.steps > 0
    assert record.winner in (0, 1, None)


def test_untrained_network_agent_is_labelled(capsys):
    agent = build_player("mcts-net", sims=4, seed=0)
    assert "untrained" in agent.name
    assert "randomly initialized" in capsys.readouterr().out


def test_play_cli_runs_without_a_checkpoint(capsys):
    play.main(["--p0", "mcts-score", "--p1", "heuristic", "--games", "2", "--sims", "10"])
    out = capsys.readouterr().out
    assert "game   2" in out and "mean payout margin" in out


def test_play_cli_verbose_prints_moves(capsys):
    play.main(["--p0", "random", "--p1", "random", "--games", "1", "--verbose"])
    assert "plays" in capsys.readouterr().out


def test_evaluate_cli_writes_json(tmp_path, capsys):
    out_file = tmp_path / "result.json"
    evaluate.main(["--a", "heuristic", "--b", "random", "--deals", "5", "--json", str(out_file)])
    data = json.loads(out_file.read_text())
    assert data["games"] == 10
    assert data["wins"] + data["losses"] + data["draws"] == 10
    assert "win rate" in capsys.readouterr().out


def test_human_player_reads_a_choice(monkeypatch, capsys):
    human = build_player("human")
    answers = iter(["abc", "99", "0"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    from envs.matgo_env import MatgoEnv
    env = MatgoEnv()
    env.reset(seed=0)
    action = human.act(env.state)

    assert action in env.legal_actions()
    out = capsys.readouterr().out
    assert "Floor:" in out and "enter a number" in out
    # The opponent's hand is never printed, only its size.
    assert "cards in hand" in out


def test_untrained_opponent_takes_the_architecture_of_the_checkpoint(tmp_path, capsys):
    from agents.factory import checkpoint_model_config
    from agents.networks.model import MatgoNet, save_checkpoint
    path = str(tmp_path / "small.pt")
    save_checkpoint(path, MatgoNet(d_model=32, card_layers=1, temporal_layers=1, max_seq_len=8))

    config = checkpoint_model_config(path)
    assert (config.d_model, config.card_layers, config.max_seq_len) == (32, 1, 8)

    untrained = build_player("mcts-net", sims=4, seed=0, model_config=config, quiet=True)
    assert untrained.searcher.evaluator.model.config == config

    out_file = tmp_path / "r.json"
    evaluate.main(["--a", "mcts-net", "--checkpoint", path, "--b", "mcts-net", "--deals", "1",
                   "--sims", "4", "--json", str(out_file)])
    assert json.loads(out_file.read_text())["games"] == 2
