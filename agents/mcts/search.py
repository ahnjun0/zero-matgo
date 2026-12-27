"""Determinized Monte Carlo tree search with PUCT selection.

Matgo hides the opponent's hand and the order of the deck. Each simulation samples
both uniformly from the cards the searching player has not seen (a determinization),
plays the sampled game forward through one shared tree, and backs up a leaf
evaluation. Visit counts at the root therefore average over possible worlds.

The search needs an *evaluator* that maps states to (policy logits, value). It can
be the neural network or a hand-written function, see ``agents/evaluators.py``.
"""
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from core.card import FULL_DECK
from core.consts import NUM_ACTIONS
from core.engine import MatgoEngine
from core.game_state import GameState
from .node import MCTSNode


def outcome_value(state: GameState, player: int, score_scale: float = 20.0) -> float:
    """Value of a finished game for ``player``: +-tanh(payout / score_scale), 0 for a draw.

    The same function labels self-play games, so search and training agree on
    what the value head predicts.
    """
    if state.winner is None:
        return 0.0
    value = math.tanh(state.final_score / score_scale)
    return value if state.winner == player else -value


def determinize(state: GameState, rng: np.random.Generator) -> GameState:
    """Sample a full state consistent with what the player to move knows.

    Known to that player: their own hand, the floor, both capture piles, the card
    waiting for a floor selection, and how many cards and pass tickets the opponent
    holds. Everything else is shuffled and dealt to the opponent's hand and the deck.
    The sample is uniform, i.e. it ignores what the opponent's earlier moves suggest.
    """
    sampled = state.clone()
    me, op = state.turn, 1 - state.turn

    known = {c.id for c in sampled.players[me].hand}
    known.update(c.id for c in sampled.floor)
    for p in sampled.players:
        known.update(c.id for c in p.collected)
    if sampled.pending_hand_card is not None:
        known.add(sampled.pending_hand_card.id)

    hidden = [c for c in FULL_DECK if c.id not in known]
    order = rng.permutation(len(hidden))
    hidden = [hidden[i] for i in order]

    # Pass tickets are public (a bomb is played openly) and stay with the opponent.
    op_hand = sampled.players[op].hand
    tickets = [c for c in op_hand if c.is_dummy]
    n_real = len(op_hand) - len(tickets)

    sampled.players[op].hand = hidden[:n_real] + tickets
    sampled.deck = hidden[n_real:]
    return sampled


@dataclass
class SearchResult:
    policy: np.ndarray          # (53,) visit-count distribution over actions
    visit_counts: np.ndarray    # (53,)
    root_value: float           # mean backed-up value for the player to move
    legal_actions: List[int]

    def best_action(self) -> int:
        return int(np.argmax(self.visit_counts))

    def sample_action(self, rng: np.random.Generator) -> int:
        """Sample in proportion to the visit counts (temperature 1)."""
        p = self.policy.astype(np.float64)
        return int(rng.choice(NUM_ACTIONS, p=p / p.sum()))


class MCTSSearcher:
    """Runs the search for one or many root states at once.

    With several roots, each round advances every tree by one simulation and sends
    all leaves to the evaluator in a single batch.

    Limitations of this design are listed in the README: nodes are keyed by action
    sequence only, so different deck flips and opponent hands share statistics, and
    the opponent is modeled as if it saw the sampled world.
    """

    def __init__(self, evaluator, simulations: int = 200, c_puct: float = 1.0,
                 dirichlet_alpha: float = 0.15, dirichlet_epsilon: float = 0.15,
                 score_scale: float = 20.0, seed: Optional[int] = None,
                 reveal: str = "none"):
        self.engine = MatgoEngine()
        self.evaluator = evaluator
        self.simulations = simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.score_scale = score_scale
        self.rng = np.random.default_rng(seed)
        # Reference modes for experiments. They cheat and are not legal players; they
        # bound what the search could gain from knowing the hidden cards.
        #   "none": sample the opponent's hand and the deck order (the real agent)
        #   "hand": the opponent's true hand is known, only the deck order is sampled
        #   "all":  the true state is searched, deck order included
        if reveal not in ("none", "hand", "all"):
            raise ValueError(f"reveal must be 'none', 'hand' or 'all', got {reveal!r}")
        self.reveal = reveal

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def search(self, root_state: GameState, history: Optional[np.ndarray] = None,
               add_noise: bool = False) -> SearchResult:
        return self.search_batch([root_state], [history], add_noise=add_noise)[0]

    def search_batch(self, root_states: Sequence[GameState],
                     histories: Optional[Sequence[Optional[np.ndarray]]] = None,
                     add_noise: bool = False) -> List[SearchResult]:
        """Search every root state for ``simulations`` simulations.

        ``histories[i]`` holds the earlier observations of the player to move in
        ``root_states[i]`` (oldest first) or None. Only the root evaluation uses it:
        inside a determinized world the search has no observation history for the
        opponent, so leaves are evaluated from their current observation alone.
        """
        if histories is None:
            histories = [None] * len(root_states)

        roots: List[MCTSNode] = []
        legal: List[List[int]] = []
        for state in root_states:
            if state.is_ended:
                raise ValueError("Cannot search a finished game")
            node = MCTSNode()
            node.turn_player_idx = state.turn
            roots.append(node)
            legal.append(self.engine.legal_actions(state))

        # A forced move needs no search.
        active = [i for i in range(len(roots)) if len(legal[i]) > 1]

        if active:
            logits, _ = self.evaluator.evaluate(
                [root_states[i] for i in active], [histories[i] for i in active])
            for i, root_logits in zip(active, logits):
                self._expand(roots[i], legal[i], root_logits)
                if add_noise:
                    self._add_dirichlet_noise(roots[i])

            for _ in range(self.simulations):
                pending: List[Tuple[MCTSNode, GameState]] = []
                for i in active:
                    node, leaf = self._descend(roots[i], root_states[i])
                    if leaf.is_ended:
                        self._backpropagate(
                            node, outcome_value(leaf, node.turn_player_idx, self.score_scale))
                    else:
                        pending.append((node, leaf))

                if pending:
                    logits, values = self.evaluator.evaluate([leaf for _, leaf in pending])
                    for (node, leaf), leaf_logits, value in zip(pending, logits, values):
                        self._expand(node, self.engine.legal_actions(leaf), leaf_logits)
                        # The evaluator scores the leaf for the player to move in it,
                        # the node stores values for its own turn player.
                        value = float(value)
                        self._backpropagate(
                            node, value if leaf.turn == node.turn_player_idx else -value)

        return [self._result(root, acts) for root, acts in zip(roots, legal)]

    def determinize(self, state: GameState) -> GameState:
        return determinize(state, self.rng)

    # ------------------------------------------------------------------
    # Search steps
    # ------------------------------------------------------------------
    def _descend(self, root: MCTSNode, root_state: GameState) -> Tuple[MCTSNode, GameState]:
        """Selection: sample a world and follow Q + U down to a leaf."""
        state = self._sample_world(root_state)
        node = root
        while node.is_expanded and not state.is_ended:
            action = node.select_action(self.c_puct, self.engine.legal_actions(state), state.turn)
            if action == -1:
                # No legal action of this world has a child yet; expand the node again.
                break
            self.engine.process_action(state, action)
            node = node.children[action]
            if node.turn_player_idx is None:
                node.turn_player_idx = state.turn
        return node, state

    def _sample_world(self, root_state: GameState) -> GameState:
        if self.reveal == "none":
            return self.determinize(root_state)
        state = root_state.clone()
        if self.reveal == "hand":
            order = self.rng.permutation(len(state.deck))
            state.deck = [state.deck[i] for i in order]
        return state

    def _expand(self, node: MCTSNode, actions: List[int], policy_logits: np.ndarray) -> None:
        """Add a child per legal action, with the softmax over legal logits as prior."""
        if not actions:
            return
        logits = np.asarray([policy_logits[a] for a in actions], dtype=np.float64)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        for action, prob in zip(actions, probs):
            if action not in node.children:
                node.children[action] = MCTSNode(parent=node, prior_prob=float(prob))
        node.is_expanded = True

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        children = list(root.children.values())
        noise = self.rng.dirichlet([self.dirichlet_alpha] * len(children))
        eps = self.dirichlet_epsilon
        for child, n in zip(children, noise):
            child.prior_prob = (1 - eps) * child.prior_prob + eps * float(n)

    @staticmethod
    def _backpropagate(node: MCTSNode, value: float) -> None:
        """Add ``value`` (for ``node``'s turn player) along the path to the root."""
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            parent = node.parent
            if parent is not None and parent.turn_player_idx != node.turn_player_idx:
                value = -value
            node = parent

    @staticmethod
    def _result(root: MCTSNode, legal_actions: List[int]) -> SearchResult:
        counts = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if len(legal_actions) == 1:
            counts[legal_actions[0]] = 1.0
        else:
            for action, child in root.children.items():
                counts[action] = child.visit_count
            if counts.sum() == 0:  # zero simulations: fall back to the prior
                for action, child in root.children.items():
                    counts[action] = child.prior_prob
        return SearchResult(
            policy=counts / counts.sum(),
            visit_counts=counts,
            root_value=root.q_value,
            legal_actions=list(legal_actions),
        )
