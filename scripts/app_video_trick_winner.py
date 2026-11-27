"""Resolve a recognized trick without access to the players' hands."""

import argparse

from schafkopf_ai.game.card import Card, Rank, Suit
from schafkopf_ai.game.game_contract import GameContract
from schafkopf_ai.game.game_type import GameType
from schafkopf_ai.game.trick import Trick


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-type", choices=("SAUSPIEL", "SOLO", "WENZ"), default="SAUSPIEL")
    parser.add_argument("suit", choices=("-", *(suit.name for suit in Suit)))
    parser.add_argument("lead", type=int, choices=range(4))
    parser.add_argument("cards", nargs=4)
    args = parser.parse_args()
    game_type = GameType[args.game_type]
    suit = None if args.suit == "-" else Suit[args.suit]
    if game_type is GameType.WENZ and suit is not None:
        parser.error("Wenz does not take a suit.")
    if game_type is GameType.SOLO and suit is None:
        parser.error("Solo requires a trump suit.")
    if game_type is GameType.SAUSPIEL and (suit is None or suit is Suit.HERZ):
        parser.error("Sauspiel requires a called suit other than Herz.")
    contract = GameContract(
        game_type,
        called_suit=suit if game_type is GameType.SAUSPIEL else None,
        trump_suit=suit if game_type is GameType.SOLO else None,
    )
    trick = Trick(starting_player=args.lead)
    for offset, token in enumerate(args.cards):
        suit, rank = token.split(":")
        trick.play_card((args.lead + offset) % 4, Card(Suit[suit], Rank[rank]))
    print(trick.winner(contract).player)


if __name__ == "__main__":
    main()
