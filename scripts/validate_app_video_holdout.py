"""Check the second screen recording against its manually read table cards."""

import json
import sys

from schafkopf_ai.game.card import Card, Rank, Suit
from schafkopf_ai.game.game_contract import GameContract
from schafkopf_ai.game.game_state import GameState
from schafkopf_ai.game.game_type import GameType

SEATS = ("Rechts", "Du", "Links", "Mitte")
LEADS = (1, 1, 0, 1, 2, 0, 3, 0)
CARDS = (
    "EICHEL:OBER HERZ:ACE HERZ:EIGHT HERZ:NINE",
    "SCHELLEN:UNTER HERZ:OBER HERZ:KING GRAS:OBER",
    "EICHEL:EIGHT EICHEL:ACE EICHEL:TEN EICHEL:KING",
    "SCHELLEN:NINE SCHELLEN:ACE SCHELLEN:KING SCHELLEN:EIGHT",
    "GRAS:TEN GRAS:EIGHT GRAS:ACE GRAS:SEVEN",
    "SCHELLEN:TEN EICHEL:NINE SCHELLEN:SEVEN HERZ:TEN",
    "GRAS:UNTER EICHEL:UNTER GRAS:NINE HERZ:SEVEN",
    "EICHEL:SEVEN GRAS:KING HERZ:UNTER SCHELLEN:OBER",
)
REFERENCE = tuple(
    (number, (lead + offset) % 4, token)
    for number, (lead, cards) in enumerate(zip(LEADS, CARDS, strict=True), start=1)
    for offset, token in enumerate(cards.split())
)


def parse_card(token: str) -> Card:
    suit, rank = token.split(":")
    return Card(Suit[suit], Rank[rank])


def replay(plays: tuple[tuple[int, int, str], ...]) -> tuple[int, int]:
    hands: list[list[Card]] = [[] for _ in SEATS]
    for _, seat, token in REFERENCE:
        hands[seat].append(parse_card(token))
    state = GameState.from_hands(
        hands,
        GameContract(GameType.SAUSPIEL, called_suit=Suit.EICHEL, declarer=2),
        starting_player=LEADS[0],
    )
    for _, seat, token in plays:
        state.play_card(seat, parse_card(token))
    right, own, left, middle = state.player_points
    return own + left, right + middle


def main() -> int:
    if replay(REFERENCE) != (54, 66):
        raise ValueError("Reference does not reproduce the app result.")

    detected = json.load(sys.stdin)
    actual = tuple((play["trick"], play["seat"], play["card"])
                   for play in detected["plays"])
    for index, expected in enumerate(REFERENCE):
        observed = actual[index] if index < len(actual) else None
        if observed != expected:
            number, seat, token = expected
            print(f"Stich {number}, {SEATS[seat]}: erwartet {token}, erkannt {observed}.")
            if detected.get("issue"):
                print(json.dumps(detected["issue"]))
            print(f"{index} aufeinanderfolgende Zuege korrekt.")
            return 1
    if len(actual) != len(REFERENCE):
        print(f"Erwartet: 32 Zuege. Erkannt: {len(actual)}.")
        return 1
    players, defenders = replay(actual)
    print(f"32 Zuege bestaetigt. Spieler: {players} Augen. Gegner: {defenders} Augen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
