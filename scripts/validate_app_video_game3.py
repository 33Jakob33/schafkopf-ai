"""Validate the video recognizer's eight tricks against the deal from Spiel 3."""

import json
import sys

from schafkopf_ai.game.card import Card, Rank, Suit
from schafkopf_ai.game.game_contract import GameContract
from schafkopf_ai.game.game_state import GameState
from schafkopf_ai.game.game_type import GameType

SEATS = ("Rechts", "Du", "Links", "Mitte")
DEAL = (
    "S:O H:K E:K E:9 S:10 S:8 G:10 G:7",
    "S:U H:10 H:7 E:A E:8 E:7 S:7 G:A",
    "E:O H:O E:U H:U H:9 E:10 S:9 G:K",
    "G:O G:U H:A H:8 G:9 G:8 S:A S:K",
)
SUITS = dict(zip("EGHS", (Suit.EICHEL, Suit.GRAS, Suit.HERZ, Suit.SCHELLEN)))
RANKS = dict(zip(
    ("7", "8", "9", "U", "O", "K", "10", "A"),
    (Rank.SEVEN, Rank.EIGHT, Rank.NINE, Rank.UNTER, Rank.OBER, Rank.KING,
     Rank.TEN, Rank.ACE),
))


def parse_hand(hand: str) -> list[Card]:
    return [Card(SUITS[suit], RANKS[rank])
            for suit, rank in (token.split(":") for token in hand.split())]


EXPECTED_PLAYS = (
    (1, 0, "GRAS:SEVEN"),
    (1, 1, "GRAS:ACE"),
    (1, 2, "GRAS:KING"),
    (1, 3, "GRAS:EIGHT"),
    (2, 1, "HERZ:SEVEN"),
    (2, 2, "EICHEL:OBER"),
    (2, 3, "HERZ:EIGHT"),
    (2, 0, "HERZ:KING"),
    (3, 2, "EICHEL:UNTER"),
    (3, 3, "HERZ:ACE"),
    (3, 0, "SCHELLEN:OBER"),
    (3, 1, "SCHELLEN:UNTER"),
    (4, 0, "EICHEL:NINE"),
    (4, 1, "EICHEL:ACE"),
    (4, 2, "EICHEL:TEN"),
    (4, 3, "GRAS:UNTER"),
    (5, 3, "GRAS:OBER"),
    (5, 0, "GRAS:TEN"),
    (5, 1, "HERZ:TEN"),
    (5, 2, "HERZ:NINE"),
    (6, 3, "SCHELLEN:ACE"),
    (6, 0, "SCHELLEN:EIGHT"),
    (6, 1, "SCHELLEN:SEVEN"),
    (6, 2, "SCHELLEN:NINE"),
    (7, 3, "GRAS:NINE"),
    (7, 0, "EICHEL:KING"),
    (7, 1, "EICHEL:EIGHT"),
    (7, 2, "HERZ:UNTER"),
    (8, 2, "HERZ:OBER"),
    (8, 3, "SCHELLEN:KING"),
    (8, 0, "SCHELLEN:TEN"),
    (8, 1, "EICHEL:SEVEN"),
)


def main() -> int:
    detected = json.load(sys.stdin)
    state = GameState.from_hands(
        [parse_hand(hand) for hand in DEAL],
        GameContract(GameType.SAUSPIEL, called_suit=Suit.GRAS, declarer=2),
        starting_player=0,
    )
    actual_plays = []
    for event in detected["plays"]:
        trick = len(state.completed_tricks) + 1
        seat = event["seat"]
        if event["trick"] != trick:
            raise ValueError(f"Expected trick {trick}, got {event['trick']}.")
        if state.current_player == 1:
            hand = ", ".join(str(card) for card in state.player(1).cards)
            legal = ", ".join(str(card) for card in state.legal_moves(1))
            print(f"Stich {trick}: Du bist dran. Hand: {hand}. Erlaubt: {legal}.")

        suit, rank = event["card"].split(":")
        card = Card(Suit[suit], Rank[rank])
        state.play_card(seat, card)
        actual_plays.append((trick, seat, event["card"]))
        print(f'{event["time_seconds"]:6.2f}s  {SEATS[seat]}: {card}')

    if tuple(actual_plays) != EXPECTED_PLAYS:
        print("Erkannte Zuege weichen vom App-Spielverlauf ab.", file=sys.stderr)
        return 1
    if state.player_points != (18, 15, 30, 57) or not state.is_complete:
        print("Stichgewinner oder Augen weichen vom Spielverlauf ab.", file=sys.stderr)
        return 1
    print("32 Zuege bestaetigt. Links und Du: 45 Augen. Rechts und Mitte: 75 Augen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
