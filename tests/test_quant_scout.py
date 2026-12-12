from pathlib import Path

import httpx
import pytest
import yaml

from schemas.player_state import InjuryStatus, PlayerState, Position, QuantSignals
from src.agents.quant_scout import QuantScout
from src.ingestion.fpl_api import FPLIngestionClient


def _make_player(
    player_id: int = 1,
    pos: Position = Position.MID,
    fdr1: int = 3,
    mins_14d: int = 180,
    is_pen: bool = False,
) -> PlayerState:
    return PlayerState(
        player_id=player_id,
        web_name=f"Player_{player_id}",
        full_name=f"Test Player {player_id}",
        team_id=1,
        team_short="ARS",
        position=pos,
        now_cost=8.5,
        status=InjuryStatus.AVAILABLE,
        chance_of_playing=100,
        selected_by_percent=20.0,
        quant=QuantSignals(
            fpl_ep_next=5.0,
            xg_per_90=0.45,
            xa_per_90=0.30,
            ict_index=80.0,
            form=6.0,
            is_penalty_taker=is_pen,
            mins_last_14_days=mins_14d,
            fixture_difficulty_next_1=fdr1,
            fixture_difficulty_next_5=3.0,
        ),
    )


def test_quant_scout_fixture_and_penalty_ordering():
    scout = QuantScout()
    easy_pen = scout.score_player(_make_player(player_id=1, fdr1=2, is_pen=True))
    hard_no_pen = scout.score_player(_make_player(player_id=2, fdr1=5, is_pen=False))

    assert easy_pen.quant.baseline_xp_mean > hard_no_pen.quant.baseline_xp_mean
    assert easy_pen.quant.baseline_xp_sigma > hard_no_pen.quant.baseline_xp_sigma


def test_quant_scout_applies_fatigue_decay():
    scout = QuantScout()
    fresh = scout.score_player(_make_player(player_id=1, mins_14d=180))
    fatigued = scout.score_player(_make_player(player_id=2, mins_14d=270))

    assert fatigued.quant.baseline_xp_mean == pytest.approx(
        fresh.quant.baseline_xp_mean * 0.90, abs=1e-3
    )


def test_quant_scout_handles_blank_gameweek():
    scout = QuantScout()
    p = _make_player(player_id=1)
    p._team_ctx = {"is_bgw": True}  # type: ignore[attr-defined]

    scored = scout.score_player(p)
    assert scored.quant.baseline_xp_mean == 0.0
    assert scored.quant.baseline_xp_horizon == 0.0


def test_ingestion_builds_player_states_from_mock_payload():
    client = FPLIngestionClient()
    mock_bootstrap = {
        "_snapshot_meta": {"target_gw": 16, "api_next_gw": 16},
        "teams": [
            {
                "id": 1,
                "short_name": "ARS",
                "strength_attack_home": 1300,
                "strength_defence_home": 1320,
            },
            {
                "id": 2,
                "short_name": "SOU",
                "strength_attack_away": 1020,
                "strength_defence_away": 1000,
            },
        ],
        "elements": [
            {
                "id": 10,
                "web_name": "Saka",
                "first_name": "Bukayo",
                "second_name": "Saka",
                "team": 1,
                "element_type": 3,
                "now_cost": 102,
                "status": "a",
                "chance_of_playing_next_round": 100,
                "selected_by_percent": "42.5",
                "minutes": 900,
                "starts": 10,
                "ep_next": "7.4",
                "expected_goals_per_90": "0.52",
                "expected_assists_per_90": "0.48",
                "ict_index": "120.5",
                "form": "8.2",
                "transfers_in_event": 85000,
                "transfers_out_event": 12000,
                "penalties_order": 1,
                "corners_and_indirect_freekicks_order": 1,
                "direct_freekicks_order": 2,
            }
        ],
    }
    mock_fixtures = [
        {
            "event": 16,
            "team_h": 1,
            "team_a": 2,
            "team_h_difficulty": 2,
            "team_a_difficulty": 5,
        }
    ]

    players = client.build_player_states(mock_bootstrap, mock_fixtures, target_gw=16)
    assert len(players) == 1
    saka = players[0]
    assert saka.web_name == "Saka"
    assert saka.now_cost == 10.2
    assert saka.quant.is_penalty_taker is True
    assert saka.quant.fixture_difficulty_next_1 == 2


def test_ingestion_rejects_mismatched_snapshot_gw():
    client = FPLIngestionClient()
    mock_bootstrap = {
        "_snapshot_meta": {"target_gw": 17, "api_next_gw": 17},
        "teams": [],
        "elements": [],
    }
    with pytest.raises(ValueError, match="Snapshot was captured for GW17"):
        client.build_player_states(mock_bootstrap, [], target_gw=16)


@pytest.mark.asyncio
async def test_sync_manager_team_writes_yaml_and_preserves_selling_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    out_yaml = tmp_path / "my_team.yaml"
    # Pre-seed an existing selling price for player_id=10 that differs from market price (10.2)
    out_yaml.write_text(
        yaml.safe_dump(
            {
                "free_transfers": 2,
                "squad": [{"player_id": 10, "selling_price": 9.9}],
            }
        ),
        encoding="utf-8",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "bootstrap-static" in url:
            elements = [
                {"id": i, "web_name": f"P{i}", "now_cost": 50 + i} for i in range(1, 16)
            ]
            elements[9]["now_cost"] = 102  # Player 10 market price = £10.2m
            return httpx.Response(200, json={"elements": elements})
        if "/picks/" in url:
            picks = [{"element": i, "position": i} for i in range(1, 16)]
            return httpx.Response(
                200, json={"picks": picks, "entry_history": {"bank": 15}}
            )
        if "/history/" in url:
            return httpx.Response(
                200, json={"chips": [{"name": "wildcard", "event": 8}]}
            )
        return httpx.Response(200, json={"id": 123456})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def mock_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_async_client)

    client = FPLIngestionClient(raw_dir=tmp_path)
    result = await client.sync_manager_team(
        manager_id=123456, target_gw=16, output_path=out_yaml
    )

    assert result["bank"] == 1.5
    assert result["free_transfers"] == 2
    assert result["chips_available"]["wildcard"] is False
    assert result["chips_available"]["free_hit"] is True
    p10 = next(item for item in result["squad"] if item["player_id"] == 10)
    assert p10["selling_price"] == 9.9  # Preserved custom selling price
