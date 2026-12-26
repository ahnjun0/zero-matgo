import unittest

from core.card import Card
from core.consts import CardType, CardCode
from core.engine import MatgoEngine
from core.game_state import GameState, GamePhase


class TestStrategicPass(unittest.TestCase):
    """A pass ticket (received after a bomb) lets the player skip playing a hand card."""

    def setUp(self):
        self.engine = MatgoEngine()
        self.state = GameState()
        self.state.phase = GamePhase.PLAY_CARD
        self.state.turn = 0
        self.state.players[0].hand = []
        self.state.players[1].hand = []

    def test_strategic_pass_validity(self):
        """Action 52 is legal exactly when holding a pass ticket (or nothing else)."""
        player = self.state.players[0]

        # Only real cards: pass is not legal.
        player.hand = [Card(0, 0, CardType.PI, CardCode.NORMAL)]
        valid_actions = self.engine.legal_actions(self.state)
        self.assertNotIn(52, valid_actions)

        # Real card and pass ticket: both are legal.
        player.hand = [
            Card(0, 0, CardType.PI, CardCode.NORMAL),
            Card(-1, 0, CardType.DUMMY, CardCode.NORMAL),
        ]
        valid_actions = self.engine.legal_actions(self.state)
        self.assertIn(52, valid_actions)
        self.assertIn(0, valid_actions)

        # Only a pass ticket: pass is the only legal action.
        player.hand = [Card(-1, 0, CardType.DUMMY, CardCode.NORMAL)]
        valid_actions = self.engine.legal_actions(self.state)
        self.assertEqual(valid_actions, [52])

    def test_strategic_pass_execution(self):
        """Action 52 consumes one pass ticket and leaves the real cards in hand."""
        player = self.state.players[0]
        dummy_card = Card(-1, 0, CardType.DUMMY, CardCode.NORMAL)
        player.hand = [Card(0, 0, CardType.PI, CardCode.NORMAL), dummy_card]

        reward, done, info = self.engine.process_action(self.state, 52)

        self.assertNotIn(dummy_card, player.hand)
        self.assertEqual(len(player.hand), 1)
        self.assertEqual(player.hand[0].id, 0)
        self.assertFalse(done)
        self.assertNotIn("error", info)

    def test_pass_without_ticket_is_rejected(self):
        self.state.players[0].hand = [Card(0, 0, CardType.PI, CardCode.NORMAL)]
        with self.assertRaises(ValueError):
            self.engine.process_action(self.state, 52)


if __name__ == '__main__':
    unittest.main()
