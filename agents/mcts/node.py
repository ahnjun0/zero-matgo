import math
from typing import Dict, Iterable, Optional


class MCTSNode:
    """Search-tree node, identified by the sequence of actions that leads to it.

    The node stores no game state. Each simulation replays the action sequence in a
    freshly sampled determinization, so one node aggregates statistics over many
    possible worlds.

    ``value_sum`` is kept from the point of view of ``turn_player_idx``, the player
    who was to move when the node was first reached.
    """

    __slots__ = ("parent", "children", "visit_count", "value_sum", "prior_prob",
                 "is_expanded", "turn_player_idx")

    def __init__(self, parent: Optional["MCTSNode"] = None, prior_prob: float = 1.0):
        self.parent = parent
        self.children: Dict[int, "MCTSNode"] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.prior_prob: float = prior_prob
        self.is_expanded: bool = False
        self.turn_player_idx: Optional[int] = None

    @property
    def q_value(self) -> float:
        """Mean value for ``turn_player_idx``; 0 for an unvisited node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def q_for(self, player: int) -> float:
        """Mean value from ``player``'s point of view (the game is zero-sum)."""
        if self.visit_count == 0:
            return 0.0
        return self.q_value if self.turn_player_idx == player else -self.q_value

    def u_value(self, c_puct: float = 1.0) -> float:
        """PUCT exploration bonus: c_puct * P * sqrt(N_parent) / (1 + N)."""
        if self.parent is None:
            return 0.0
        return c_puct * self.prior_prob * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)

    def select_action(self, c_puct: float, legal_actions: Iterable[int], mover: int) -> int:
        """Pick the child maximizing Q + U among the actions legal in this determinization.

        Q is taken from the point of view of ``mover``, the player choosing here.
        A child usually belongs to the other player, so its stored value has to be
        negated; using it as it is would make every player pick the move that is best
        for the opponent.

        Returns -1 if none of the legal actions has a child yet.
        """
        best_score = -float("inf")
        best_action = -1
        for action in legal_actions:
            child = self.children.get(action)
            if child is None:
                continue
            score = child.q_for(mover) + child.u_value(c_puct)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action
