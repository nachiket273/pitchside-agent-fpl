import json
from pathlib import Path

import pytest

from src.pipeline.run_post_gw import run_post_gw_pipeline
from src.pipeline.run_pre_gw import run_pre_gw_pipeline


@pytest.mark.asyncio
async def test_end_to_end_offline_pre_and_post_gw(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    # Build a valid 20-player, 10-club fixture snapshot so MILP solves cleanly
    teams = [
        {
            "id": tid,
            "short_name": f"T{tid:02d}",
            "strength_attack_home": 1150,
            "strength_attack_away": 1150,
            "strength_defence_home": 1150,
            "strength_defence_away": 1150,
        }
        for tid in range(1, 11)
    ]

    # 20 players: 2 GKP, 6 DEF, 8 MID, 4 FWD across 10 clubs
    pos_cycle = [1, 2, 2, 2, 3, 3, 3, 3, 4, 4] * 2
    elements = []
    live_elements = []

    for idx, el_type in enumerate(pos_cycle, start=1):
        team_id = ((idx - 1) % 10) + 1
        elements.append(
            {
                "id": idx,
                "web_name": f"Player{idx}",
                "first_name": "Test",
                "second_name": f"Player{idx}",
                "team": team_id,
                "element_type": el_type,
                "now_cost": 55,  # £5.5m -> 15 players = £82.5m (comfortably under £99m reserve)
                "status": "a",
                "chance_of_playing_next_round": 100,
                "selected_by_percent": "25.0" if idx <= 12 else "5.0",
                "minutes": 900,
                "starts": 10,
                "ep_next": "5.5",
                "expected_goals_per_90": "0.35",
                "expected_assists_per_90": "0.25",
                "ict_index": "75.0",
                "form": "6.0",
                "transfers_in_event": 10000,
                "transfers_out_event": 2000,
                "penalties_order": 1 if idx in {5, 9} else None,
                "corners_and_indirect_freekicks_order": None,
                "direct_freekicks_order": None,
                "news": "",
            }
        )
        live_elements.append(
            {
                "id": idx,
                "stats": {
                    "minutes": 90,
                    "total_points": 6,
                    "expected_goals": "0.30",
                    "expected_assists": "0.20",
                },
            }
        )

    fixtures = [
        {
            "event": 16,
            "team_h": tid,
            "team_a": tid + 1,
            "team_h_difficulty": 3,
            "team_a_difficulty": 3,
        }
        for tid in range(1, 10, 2)
    ]

    (raw_dir / "gw_16_bootstrap.json").write_text(
        json.dumps(
            {"_snapshot_meta": {"target_gw": 16}, "teams": teams, "elements": elements}
        )
    )
    (raw_dir / "gw_16_fixtures.json").write_text(json.dumps(fixtures))
    (raw_dir / "gw_16_news.json").write_text(json.dumps([]))
    (raw_dir / "gw_16_live.json").write_text(json.dumps({"elements": live_elements}))

    # 1. Run Pre-GW Pipeline (offline mode)
    drafts_path = await run_pre_gw_pipeline(
        gameweek=16,
        offline=True,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )
    assert drafts_path.exists()
    assert (processed_dir / "gw_16_players.json").exists()
    assert (processed_dir / "gw_16_scouting_report.md").exists()

    # 2. Run Post-GW Retrospective Pipeline (offline + dry_run so repo weights.yaml stays clean)
    retro_path = await run_post_gw_pipeline(
        gameweek=16,
        offline=True,
        dry_run=True,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
    )
    assert retro_path.exists()
