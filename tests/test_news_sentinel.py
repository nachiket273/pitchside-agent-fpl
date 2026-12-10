from types import SimpleNamespace

import pytest

from schemas.player_state import (
    InjuryStatus,
    PlayerState,
    Position,
    QualitativeModifier,
    QuantSignals,
)
from src.agents.news_sentinel import QualitativeSentinel
from src.ingestion.news_scraper import NewsScraper


def _sample_player(
    player_id: int = 10, web_name: str = "Saka", team_short: str = "ARS"
) -> PlayerState:
    return PlayerState(
        player_id=player_id,
        web_name=web_name,
        full_name=f"Test {web_name}",
        team_id=1,
        team_short=team_short,
        position=Position.MID,
        now_cost=10.2,
        status=InjuryStatus.DOUBTFUL,
        chance_of_playing=75,
        quant=QuantSignals(fpl_ep_next=6.5, baseline_xp_mean=6.8),
    )


def test_build_player_news_context_matches_fpl_and_rss():
    player = _sample_player(player_id=10, web_name="Saka", team_short="ARS")
    bootstrap = {
        "elements": [
            {"id": 10, "news": "Hamstring tightness - 75% chance of playing"},
            {"id": 99, "news": ""},
        ]
    }
    rss = [
        {
            "source": "BBC Football",
            "title": "Arteta gives Saka fitness update ahead of weekend",
            "summary": "Bukayo Saka trained lightly on Thursday before Arsenal host Southampton.",
        },
        {
            "source": "BBC Football",
            "title": "Unrelated transfer rumor",
            "summary": "Nothing about Arsenal here.",
        },
    ]

    ctx = NewsScraper.build_player_news_context([player], bootstrap, rss)
    assert 10 in ctx
    assert len(ctx[10]) == 2
    assert "[FPL Official]" in ctx[10][0]
    assert "Saka" in ctx[10][1]


@pytest.mark.asyncio
async def test_sentinel_parses_structured_llm_output():
    expected = QualitativeModifier(
        minutes_risk_multiplier=0.75,
        morale_tactical_multiplier=1.05,
        confidence=0.85,
        risk_tags=["hamstring_tightness"],
        evidence_summary="Trained lightly on Thursday; 75% chance to start.",
    )

    class MockCompletions:
        async def parse(self, **kwargs):
            msg = SimpleNamespace(parsed=expected)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    mock_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=MockCompletions()))
    )

    sentinel = QualitativeSentinel(client=mock_client)  # type: ignore[arg-type]
    player = _sample_player()
    result = await sentinel.evaluate_player(
        player, ["[FPL Official] Hamstring tightness"]
    )

    assert result.minutes_risk_multiplier == 0.75
    assert result.morale_tactical_multiplier == 1.05
    assert "hamstring_tightness" in result.risk_tags


@pytest.mark.asyncio
async def test_sentinel_graceful_fallback_on_llm_error():
    class FailingCompletions:
        async def parse(self, **kwargs):
            raise ConnectionError("Ollama daemon offline")

    mock_client = SimpleNamespace(
        beta=SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
    )

    sentinel = QualitativeSentinel(client=mock_client)  # type: ignore[arg-type]
    player = _sample_player()
    result = await sentinel.evaluate_player(player, ["[FPL Official] Knock"])

    assert result.minutes_risk_multiplier == 1.0
    assert result.morale_tactical_multiplier == 1.0
    assert result.confidence == 0.0
    assert "llm_fallback" in result.risk_tags
