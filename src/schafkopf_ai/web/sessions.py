"""In-memory single-user game sessions, backed by the real Schafkopf engine.

Development-only storage: sessions disappear when the API restarts.
Only the human player's hand is serialized. Other hands stay server-side.
"""

from __future__ import annotations

import random
import secrets
from dataclasses import dataclass
from pathlib import Path

from schafkopf_ai.agents.agent import Agent
from schafkopf_ai.agents.heuristic_agent import HeuristicAgent
from schafkopf_ai.agents.heuristic_bidding_random_card_agent import (
    HeuristicBiddingRandomCardAgent,
)
from schafkopf_ai.agents.random_agent import RandomAgent
from schafkopf_ai.agents.rollout_card_play_agent import RolloutCardPlayAgent
from schafkopf_ai.agents.strategic_heuristic_agent import StrategicHeuristicAgent
from schafkopf_ai.evaluation.paired import EvaluationAgentSpec, load_evaluation_agent
from schafkopf_ai.game.bidding import BiddingAction, BiddingState
from schafkopf_ai.game.card import Card
from schafkopf_ai.game.deck import Deck
from schafkopf_ai.game.game_result import result_from_game_state
from schafkopf_ai.game.game_state import GameState
from schafkopf_ai.game.rules import RAMSCH_RULES
from schafkopf_ai.game.settlement import settlement_from_game_state
from schafkopf_ai.search.rollout import MonteCarloActionEvaluator
from schafkopf_ai.training.card_play_encoding import card_to_action_index

# Checkpoints are generated locally, not stored in Git.
# Paths follow the existing trainer defaults.
MODEL_PATHS = {
    "bc": Path("models/behavior_cloning/card_play_mlp.pt"),
    "dagger": Path("models/behavior_cloning/card_play_dagger.pt"),
    "ppo": Path("models/ppo/card_play_ppo_best.pt"),
    "q": Path("models/action_values/card_play_q_v2.pt"),
    "multihead": Path("models/behavior_cloning/card_play_multihead_v2.pt"),
    "specialist": Path("models/behavior_cloning/specialists_v2/specialists.json"),
}
AGENT_LABELS = {
    "heuristic": "Heuristic",
    "strategic": "Strategic Heuristic",
    "heuristic-bid-random": "Heuristic Bid / Random Play",
    "random": "Random",
    "rollout": "Rollout (8)",
    "bc": "Behavior Cloning",
    "dagger": "DAgger",
    "ppo": "PPO",
    "q": "Q / Action Value",
    "multihead": "Multi-Head",
    "specialist": "Specialists",
}
AGENT_KINDS = tuple(AGENT_LABELS)


def model_catalog() -> list[dict[str, str | bool]]:
    return [
        {
            "id": kind,
            "label": label,
            "available": kind not in MODEL_PATHS or MODEL_PATHS[kind].is_file(),
            "reason": (
                ""
                if kind not in MODEL_PATHS or MODEL_PATHS[kind].is_file()
                else f"Checkpoint fehlt: {MODEL_PATHS[kind]}"
            ),
        }
        for kind, label in AGENT_LABELS.items()
    ]


HUMAN = 0
MAX_SESSIONS = 100


def make_agent(kind: str, seed: int) -> Agent:
    if kind == "heuristic":
        return HeuristicAgent()
    if kind == "strategic":
        return StrategicHeuristicAgent()
    if kind == "heuristic-bid-random":
        return HeuristicBiddingRandomCardAgent(rng=random.Random(seed))
    if kind == "random":
        return RandomAgent(rng=random.Random(seed))
    if kind == "rollout":
        return RolloutCardPlayAgent(samples_per_action=8, seed=seed)
    if kind in MODEL_PATHS:
        checkpoint = MODEL_PATHS[kind]
        if not checkpoint.is_file():
            raise ValueError(f"Checkpoint fehlt für {kind}: {checkpoint}")
        return load_evaluation_agent(
            EvaluationAgentSpec(kind=kind, name=kind, checkpoint=checkpoint),
            device="cpu",
        )
    raise ValueError(f"Unknown agent kind: {kind}")


def card_id(card: Card) -> str:
    return f"{card.suit.name}:{card.rank.name}"


def card_json(card: Card) -> dict[str, str]:
    return {"id": card_id(card), "suit": card.suit.value, "rank": card.rank.value}


def action_label(action: BiddingAction) -> str:
    if action.contract is not None:
        contract = action.contract
        extra = contract.called_suit or contract.trump_suit
        return f"{contract.game_type.value}" + (f" {extra.value}" if extra else "")
    if action.bid_value is not None:
        return f"Steigern auf {action.bid_value}"
    return {
        "PASS": "Weiter",
        "PLAY": "Ich spiele",
        "HOLD": "Halten",
    }.get(action.action_type.name, action.action_type.name)


@dataclass
class Session:
    agents: tuple[Agent, Agent, Agent, Agent]
    bidding: BiddingState
    state: GameState | None
    seed: int
    names: tuple[str, str, str, str]
    redeals: int = 0
    last_trick: list[dict] | None = None
    announcement: str | None = None
    analysis: bool = False
    pending_action: BiddingAction | Card | None = None
    pending_info: dict | None = None
    step_index: int = 0

    def preview(self) -> dict | None:
        """Predict a decision once, then cache that exact action for next step.

        The model only sees its own observation. The omniscient card display
        is produced separately and must never enter agent inference.
        """
        if not self.analysis:
            return None
        if self.pending_info is not None:
            return self.pending_info
        if self.state is None:
            if self.bidding.is_complete:
                return {
                    "kind": "transition",
                    "player": None,
                    "message": "Bietrunde beenden und Spiel beginnen",
                    "options": [],
                }
            player = self.bidding.current_player
            if player is None:
                return None
            legal = self.bidding.legal_actions(player)
            action = self.agents[player].choose_bidding_action(
                self.bidding.observation_for(player),
                legal,
            )
            if action not in legal:
                raise RuntimeError("Agent proposed an illegal bid")
            self.pending_action = action
            self.pending_info = {
                "kind": "bidding",
                "player": player,
                "chosen": action_label(action),
                "message": "Modellentscheidung (keine numerischen Gebotswerte)",
                "options": [
                    {
                        "id": str(i),
                        "label": action_label(a),
                        "selected": a == action,
                        "value": None,
                        "rank": None,
                    }
                    for i, a in enumerate(legal)
                ],
            }
            return self.pending_info
        if self.state.is_complete:
            return None
        player = self.state.current_player
        if player is None:
            return None
        legal_cards = self.state.legal_moves(player)
        observation = self.state.observation_for(player)
        chosen = self.agents[player].choose_card(observation, legal_cards)
        if chosen not in legal_cards:
            raise RuntimeError("Agent proposed an illegal card")
        self.pending_action = chosen
        # A separate, public-observation-only 4-sample rollout provides
        # comparable values even if the active model is a heuristic or neural
        # policy without exposed action scores.
        agent = self.agents[player]
        native = getattr(agent, "last_action_values", ())
        q_values = getattr(agent, "last_q_values", ())
        if native:
            values = {entry.card: entry.mean_payment for entry in native}
            source = "Rollout-Modell: erwartete Auszahlung"
        elif q_values:
            values = {
                card: q_values[card_to_action_index(card)] for card in legal_cards
            }
            source = "Q-Modell: geschätzte Auszahlung"
        elif len(legal_cards) > 1:
            estimates = MonteCarloActionEvaluator(
                samples_per_action=4,
                seed=self.seed + self.step_index * 1009 + 77,
            ).evaluate(observation, legal_cards)
            values = {estimate.card: estimate.mean_payment for estimate in estimates}
            source = "Vergleichsschätzung: 4 Rollouts je Karte (nicht Modell-intern)"
        else:
            values = {}
            source = "Nur eine legale Karte, keine Bewertung erforderlich"
        sorted_cards = sorted(
            legal_cards, key=lambda card: values.get(card, float("-inf")), reverse=True
        )
        ranks = {card: i + 1 for i, card in enumerate(sorted_cards)}
        self.pending_info = {
            "kind": "card",
            "player": player,
            "chosen": card_id(chosen),
            "message": source,
            "options": [
                {
                    "id": card_id(card),
                    "label": str(card),
                    "selected": card == chosen,
                    "value": round(values[card], 2) if card in values else None,
                    "rank": ranks[card] if card in values else None,
                }
                for card in legal_cards
            ],
        }
        return self.pending_info

    def analysis_step(self) -> None:
        if not self.analysis:
            raise ValueError("Not an analysis session")
        info = self.preview()
        if info is None:
            return
        if info["kind"] == "transition":
            # Contract creation is an internal transition, not a new move.
            self.advance(max_actions=1)
        elif info["kind"] == "bidding":
            player = self.bidding.current_player
            action = self.pending_action
            if player is None or not isinstance(action, BiddingAction):
                raise RuntimeError("No cached bid")
            self.bidding.apply_action(player, action)
            self.announcement = f"{self.names[player]}: {action_label(action)}"
            if self.bidding.is_complete:
                self.advance(max_actions=1)
        else:
            if self.state is None:
                raise RuntimeError("Card play has not started")
            player = self.state.current_player
            action = self.pending_action
            if player is None or not isinstance(action, Card):
                raise RuntimeError("No cached card")
            self.state.play_card(player, action)
            self.announcement = f"{self.names[player]} spielt {action}"
            self._capture_trick()
        self.pending_action = None
        self.pending_info = None
        self.step_index += 1

    def advance(self, max_actions: int = 500) -> None:
        """Run automatic agents only until the next human action/end."""
        for _ in range(max_actions):
            if self.state is None:
                if self.bidding.is_complete:
                    result = self.bidding.result()
                    if result.requires_redeal:
                        self.redeals += 1
                        if self.redeals > 100:
                            raise RuntimeError("Too many redeals")
                        rng = random.Random(self.seed + self.redeals * 1009)
                        deck = Deck()
                        deck.shuffle(rng)
                        self.bidding = BiddingState(
                            hands=deck.deal(),
                            rules=RAMSCH_RULES,
                            starting_player=0,
                        )
                        continue
                    if result.contract is None:
                        raise RuntimeError("No contract after bidding")
                    self.announcement = f"Gespielt wird: {action_label(BiddingAction.announce(result.contract))}"
                    self.state = GameState.from_hands(
                        self.bidding.hands,
                        contract=result.contract,
                        starting_player=0,
                    )
                    continue
                player = self.bidding.current_player
                if player == HUMAN:
                    return
                if player is None:
                    continue
                legal = self.bidding.legal_actions(player)
                action = self.agents[player].choose_bidding_action(
                    self.bidding.observation_for(player), legal
                )
                self.bidding.apply_action(player, action)
                self.announcement = f"{self.names[player]}: {action_label(action)}"
                continue
            if self.state.is_complete or self.state.current_player == HUMAN:
                return
            player = self.state.current_player
            if player is None:
                return
            cards = self.state.legal_moves(player)
            chosen = self.agents[player].choose_card(
                self.state.observation_for(player), cards
            )
            if chosen not in cards:
                raise RuntimeError(f"Agent {player} returned illegal card")
            self.state.play_card(player, chosen)
            self.announcement = f"{self.names[player]} spielt {chosen}"
            self._capture_trick()
        if max_actions >= 500:
            raise RuntimeError("Auto-play exceeded safe action limit")

    def _capture_trick(self) -> None:
        if self.state is None:
            return
        if self.state.completed_tricks:
            trick = self.state.completed_tricks[-1]
            plays = [
                {"player": play.player, "card": card_json(play.card)}
                for play in trick.plays
            ]
            self.last_trick = plays

    def view(self, session_id: str) -> dict:
        state = self.state
        analysis_info = self.preview() if self.analysis else None
        visible_hands = (
            [
                [card_json(card) for card in hand]
                for hand in (
                    self.bidding.hands
                    if state is None
                    else tuple(player.cards for player in state.players)
                )
            ]
            if self.analysis
            else None
        )
        if state is None:
            legal = (
                self.bidding.legal_actions(HUMAN)
                if self.bidding.current_player == HUMAN
                else ()
            )
            return {
                "id": session_id,
                "phase": "bidding",
                "analysis": self.analysis,
                "analysis_preview": analysis_info,
                "all_hands": visible_hands,
                "step_index": self.step_index,
                "current_player": self.bidding.current_player,
                "hand": [card_json(c) for c in self.bidding.hands[HUMAN]],
                "legal_cards": [],
                "bidding_actions": [
                    {"id": str(i), "label": action_label(a)}
                    for i, a in enumerate(legal)
                ],
                "players": [
                    {"name": self.names[i], "cards": 8, "points": 0} for i in range(4)
                ],
                "trick": [],
                "last_trick": self.last_trick or [],
                "contract": None,
                "payments": None,
                "trick_number": 0,
                "redeals": self.redeals,
                "announcement": self.announcement,
                "bidding_history": [
                    {"player": event.player_index, "action": action_label(event.action)}
                    for event in self.bidding.history
                ],
            }
        completed = state.is_complete
        observation = state.observation_for(HUMAN)
        legal_cards = state.legal_moves(HUMAN) if state.current_player == HUMAN else ()
        contract = state.contract
        result = result_from_game_state(state) if completed else None
        settlement = (
            settlement_from_game_state(state, result) if result is not None else None
        )
        return {
            "id": session_id,
            "phase": "finished" if completed else "playing",
            "analysis": self.analysis,
            "analysis_preview": analysis_info,
            "all_hands": visible_hands,
            "step_index": self.step_index,
            "current_player": state.current_player,
            "hand": [card_json(c) for c in observation.hand],
            "legal_cards": [card_id(c) for c in legal_cards],
            "bidding_actions": [],
            "players": [
                {
                    "name": self.names[i],
                    "cards": len(state.player(i).cards)
                    if i == HUMAN
                    else 8
                    - sum(
                        1
                        for trick in state.completed_tricks
                        for p in trick.plays
                        if p.player == i
                    )
                    - (
                        sum(1 for p in state.current_trick.plays if p.player == i)
                        if state.current_trick
                        else 0
                    ),
                    "points": state.player_points[i],
                }
                for i in range(4)
            ],
            "trick": (
                [
                    {"player": p.player, "card": card_json(p.card)}
                    for p in state.current_trick.plays
                ]
                if state.current_trick
                else []
            ),
            "last_trick": self.last_trick or [],
            "contract": {
                "type": contract.game_type.value,
                "declarer": contract.declarer,
                "called_suit": contract.called_suit.value
                if contract.called_suit
                else None,
                "trump_suit": contract.trump_suit.value
                if contract.trump_suit
                else None,
            },
            "payments": list(settlement.payments) if settlement else None,
            "trick_number": len(state.completed_tricks) + (0 if completed else 1),
            "redeals": self.redeals,
            "bidding_history": [
                {"player": e.player_index, "action": action_label(e.action)}
                for e in self.bidding.history
            ],
        }


sessions: dict[str, Session] = {}


def new_session(
    opponents: list[str], seed: int | None = None, analysis: bool = False
) -> tuple[str, dict]:
    if len(opponents) != 3 or any(kind not in AGENT_KINDS for kind in opponents):
        raise ValueError("Exactly three supported opponent models required")
    if len(sessions) >= MAX_SESSIONS:
        raise RuntimeError("Too many active sessions; restart development server")
    chosen_seed = seed if seed is not None else secrets.randbelow(2**31)
    rng = random.Random(chosen_seed)
    deck = Deck()
    deck.shuffle(rng)
    hands = deck.deal()
    first, second, third = opponents
    agents = (
        HeuristicAgent(),
        make_agent(first, chosen_seed + 997),
        make_agent(second, chosen_seed + 2 * 997),
        make_agent(third, chosen_seed + 3 * 997),
    )
    session = Session(
        agents=agents,
        bidding=BiddingState(hands=hands, rules=RAMSCH_RULES),
        state=None,
        seed=chosen_seed,
        analysis=analysis,
        names=("Du", first.capitalize(), second.capitalize(), third.capitalize()),
    )
    session_id = secrets.token_urlsafe(18)
    sessions[session_id] = session
    if not analysis:
        session.advance(max_actions=1)
    return session_id, session.view(session_id)


def play(session_id: str, action_id: str | None, card: str | None) -> dict:
    session = sessions[session_id]
    if session.analysis:
        raise ValueError("Analysis games advance only through the step endpoint")
    if session.state is None:
        if (
            action_id is None
            or card is not None
            or session.bidding.current_player != HUMAN
        ):
            raise ValueError("Expected a bidding action")
        legal = session.bidding.legal_actions(HUMAN)
        try:
            action = legal[int(action_id)]
        except (ValueError, IndexError) as exc:
            raise ValueError("Invalid bidding action") from exc
        session.bidding.apply_action(HUMAN, action)
        session.announcement = f"Du: {action_label(action)}"
    else:
        if session.state.is_complete:
            raise ValueError("Game already complete")
        if (
            card is None
            or action_id is not None
            or session.state.current_player != HUMAN
        ):
            raise ValueError("Expected a legal card")
        legal_cards = session.state.legal_moves(HUMAN)
        selected = next((c for c in legal_cards if card_id(c) == card), None)
        if selected is None:
            raise ValueError("Card is not legal")
        session.state.play_card(HUMAN, selected)
        session.announcement = f"Du spielst {selected}"
        session._capture_trick()
    session.advance(max_actions=1)
    return session.view(session_id)


def advance_one(session_id: str) -> dict:
    session = sessions[session_id]
    if session.analysis:
        session.analysis_step()
        return session.view(session_id)
    if session.state is None and session.bidding.current_player == HUMAN:
        return session.view(session_id)
    if session.state is not None and (
        session.state.is_complete or session.state.current_player == HUMAN
    ):
        return session.view(session_id)
    session.advance(max_actions=1)
    return session.view(session_id)


def set_analysis_mode(session_id: str, enabled: bool) -> dict:
    """Switch display/stepping policy without changing the dealt game."""
    session = sessions[session_id]
    session.analysis = enabled
    session.pending_action = None
    session.pending_info = None
    return session.view(session_id)
