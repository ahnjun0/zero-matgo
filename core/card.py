from dataclasses import dataclass

from .consts import CardType, CardCode


@dataclass(frozen=True)
class Card:
    """A hwatu card. Immutable, so game states can share card objects when cloned."""
    id: int          # 0..47, also the index used by the observation encoder (-1 for a pass ticket)
    month: int       # 1..12 (0 for a pass ticket)
    type: CardType
    code: CardCode = CardCode.NORMAL

    def __repr__(self):
        return f"<{card_label(self)}>"

    @property
    def is_ssang_pi(self) -> bool:
        return self.code == CardCode.SSANG_PI

    @property
    def is_dummy(self) -> bool:
        return self.type == CardType.DUMMY

    @property
    def is_gukjin(self) -> bool:
        """September animal card, which its owner may count as a double junk instead."""
        return self.month == 9 and self.type == CardType.YUL


# A bomb empties the hand faster than one card per turn. The player gets a pass
# ticket for each missing card so that both hands still run out together.
DUMMY_CARD = Card(-1, 0, CardType.DUMMY, CardCode.NORMAL)

# ---------------------------------------------------------------------------
# The standard 48-card deck, ordered by month and then by rank within a month.
# ---------------------------------------------------------------------------
_raw_cards_data = [
    # January (pine)
    (1, CardType.KWANG, CardCode.NORMAL),
    (1, CardType.TTI, CardCode.HONG_DAN),
    (1, CardType.PI, CardCode.NORMAL),
    (1, CardType.PI, CardCode.NORMAL),
    # February (plum)
    (2, CardType.YUL, CardCode.GODORI),
    (2, CardType.TTI, CardCode.HONG_DAN),
    (2, CardType.PI, CardCode.NORMAL),
    (2, CardType.PI, CardCode.NORMAL),
    # March (cherry)
    (3, CardType.KWANG, CardCode.NORMAL),
    (3, CardType.TTI, CardCode.HONG_DAN),
    (3, CardType.PI, CardCode.NORMAL),
    (3, CardType.PI, CardCode.NORMAL),
    # April (wisteria)
    (4, CardType.YUL, CardCode.GODORI),
    (4, CardType.TTI, CardCode.CHO_DAN),
    (4, CardType.PI, CardCode.NORMAL),
    (4, CardType.PI, CardCode.NORMAL),
    # May (iris)
    (5, CardType.YUL, CardCode.NORMAL),
    (5, CardType.TTI, CardCode.CHO_DAN),
    (5, CardType.PI, CardCode.NORMAL),
    (5, CardType.PI, CardCode.NORMAL),
    # June (peony)
    (6, CardType.YUL, CardCode.NORMAL),
    (6, CardType.TTI, CardCode.CHUNG_DAN),
    (6, CardType.PI, CardCode.NORMAL),
    (6, CardType.PI, CardCode.NORMAL),
    # July (bush clover)
    (7, CardType.YUL, CardCode.NORMAL),
    (7, CardType.TTI, CardCode.CHO_DAN),
    (7, CardType.PI, CardCode.NORMAL),
    (7, CardType.PI, CardCode.NORMAL),
    # August (pampas)
    (8, CardType.KWANG, CardCode.NORMAL),
    (8, CardType.YUL, CardCode.GODORI),
    (8, CardType.PI, CardCode.NORMAL),
    (8, CardType.PI, CardCode.NORMAL),
    # September (chrysanthemum); the animal card is the gukjin
    (9, CardType.YUL, CardCode.NORMAL),
    (9, CardType.TTI, CardCode.CHUNG_DAN),
    (9, CardType.PI, CardCode.NORMAL),
    (9, CardType.PI, CardCode.SSANG_PI),
    # October (maple)
    (10, CardType.YUL, CardCode.NORMAL),
    (10, CardType.TTI, CardCode.CHUNG_DAN),
    (10, CardType.PI, CardCode.NORMAL),
    (10, CardType.PI, CardCode.NORMAL),
    # November (paulownia)
    (11, CardType.KWANG, CardCode.NORMAL),
    (11, CardType.PI, CardCode.SSANG_PI),
    (11, CardType.PI, CardCode.NORMAL),
    (11, CardType.PI, CardCode.NORMAL),
    # December (rain)
    (12, CardType.KWANG, CardCode.BI_KWANG),
    (12, CardType.YUL, CardCode.NORMAL),
    (12, CardType.TTI, CardCode.NORMAL),
    (12, CardType.PI, CardCode.SSANG_PI),
]

FULL_DECK = [Card(i, *data) for i, data in enumerate(_raw_cards_data)]

_TYPE_LABEL = {
    CardType.KWANG: "bright",
    CardType.YUL: "animal",
    CardType.TTI: "ribbon",
    CardType.PI: "junk",
    CardType.DUMMY: "pass",
}
_CODE_LABEL = {
    CardCode.BI_KWANG: "rain",
    CardCode.GODORI: "bird",
    CardCode.HONG_DAN: "red-poem",
    CardCode.CHO_DAN: "red",
    CardCode.CHUNG_DAN: "blue",
    CardCode.SSANG_PI: "double",
}


def card_label(card: Card) -> str:
    """Short human-readable label, e.g. ``02 animal(bird)`` or ``11 junk(double)``."""
    if card.is_dummy:
        return "pass ticket"
    label = f"{card.month:02d} {_TYPE_LABEL[card.type]}"
    if card.is_gukjin:
        return label + "(gukjin)"
    if card.code in _CODE_LABEL:
        label += f"({_CODE_LABEL[card.code]})"
    return label
