from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.player_state import (
    DraftSquad,
    InjuryStatus,
    PlayerState,
    Position,
    QualitativeModifier,
    QuantSignals,
)
from src.agents.narrator import ChiefAnalystNarrator


def _make_players() -> list[PlayerState]:
    players: list[PlayerState] = []
    for pid in range(1, 17):
        pos = (
            Position.GKP
            if pid <= 2
            else (
                Position.DEF
                if pid <= 7
                else (Position.MID if pid <= 12 else Position.FWD)
            )
        )
        players.append(
            PlayerState(
                player_id=pid,
                web_name=f"Star_{pid}",
                full_name=f"Player Star {pid}",
                team_id=(pid % 8) + 1,
                team_short=f"TM{(pid % 8) + 1}",
                position=pos,
                now_cost=6.0,
                status=InjuryStatus.AVAILABLE,
                chance_of_playing=100,
                quant=QuantSignals(
                    fpl_ep_next=5.5,
                    implied_goal_prob=0.35,
                    implied_cs_prob=0.30,
                    top_10k_eo=0.45,
                    baseline_xp_mean=5.8,
                    baseline_xp_horizon=28.0,
                    baseline_xp_sigma=2.0,
                ),
                qual=QualitativeModifier(
                    minutes_risk_multiplier=0.85 if pid == 5 else 1.0,
                    morale_tactical_multiplier=1.10 if pid == 10 else 1.0,
                    risk_tags=["rotation_watch"] if pid == 5 else [],
                    evidence_summary=(
                        "Midweek cup fatigue noted."
                        if pid == 5
                        else "No major team news reported."
                    ),
                ),
            )
        )
    return players


def _make_drafts() -> dict:
    return {
        "shield_floor": DraftSquad(
            profile_name="shield_floor",
            display_title="Option A: The Shield",
            gameweek=16,
            total_cost=99.0,
            starting_xi_ids=[1, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15],
            bench_ids=[2, 6, 7, 12],
            captain_id=10,
            vice_captain_id=13,
            projected_starting_xp=69.6,
        ),
        "spear_ceiling": DraftSquad(
            profile_name="spear_ceiling",
            display_title="Option B: The Spear",
            gameweek=16,
            total_cost=98.5,
            starting_xi_ids=[1, 3, 4, 6, 8, 9, 10, 12, 13, 14, 16],
            bench_ids=[2, 5, 7, 11],
            captain_id=16,
            vice_captain_id=10,
            projected_starting_xp=71.2,
        ),
        "horizon_value": DraftSquad(
            profile_name="horizon_value",
            display_title="Option C: The Horizon",
            gameweek=16,
            total_cost=98.0,
            starting_xi_ids=[1, 3, 4, 7, 8, 9, 10, 11, 13, 14, 15],
            bench_ids=[2, 5, 6, 12],
            captain_id=10,
            vice_captain_id=14,
            projected_starting_xp=68.8,
        ),
    }


@pytest.mark.asyncio
async def test_narrator_generates_weekly_briefing_with_llm(tmp_path: Path):
    class MockCompletions:
        async def create(self, **kwargs):
            msg = SimpleNamespace(
                content="### Scout Take\nStrong core anchored by Star_10."
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions()))

    narrator = ChiefAnalystNarrator(client=mock_client)  # type: ignore[arg-type]
    players = _make_players()
    drafts = _make_drafts()

    report = await narrator.generate_weekly_briefing(
        drafts, players, output_dir=tmp_path
    )

    assert "Gameweek 16 — Pitchside Multi-Agent Scouting Report" in report
    assert "Portfolio Comparison Matrix" in report
    assert "**Star_10**" in report  # Universal consensus pick across all 3 drafts
    assert (tmp_path / "gw_16_scouting_report.md").exists()


@pytest.mark.asyncio
async def test_narrator_fallback_when_llm_offline(tmp_path: Path):
    class FailingCompletions:
        async def create(self, **kwargs):
            raise ConnectionError("Ollama offline")

    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FailingCompletions())
    )

    narrator = ChiefAnalystNarrator(client=mock_client)  # type: ignore[arg-type]
    players = _make_players()
    drafts = _make_drafts()

    report = await narrator.generate_weekly_briefing(
        drafts, players, output_dir=tmp_path
    )

    assert "Watchlist & Risks" in report
    assert "Star_5" in report  # Flagged due to minutes_risk_multiplier=0.85
