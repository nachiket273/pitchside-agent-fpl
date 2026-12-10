from pathlib import Path

import pytest
import yaml

from schemas.player_state import (
    DraftSquad,
    ErrorCategory,
    InjuryStatus,
    PlayerState,
    Position,
    QuantSignals,
)
from src.agents.retrospective import RetrospectiveEvaluator


def _setup_weights_copy(tmp_path: Path) -> Path:
    src = Path("config/weights.yaml")
    dst = tmp_path / "weights.yaml"
    dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    return dst


def _make_player(pid: int, pred_xp: float = 6.0) -> PlayerState:
    return PlayerState(
        player_id=pid,
        web_name=f"P{pid}",
        full_name=f"Player {pid}",
        team_id=(pid % 8) + 1,
        team_short="ARS",
        position=Position.MID,
        now_cost=7.5,
        status=InjuryStatus.AVAILABLE,
        chance_of_playing=100,
        quant=QuantSignals(fpl_ep_next=pred_xp, baseline_xp_mean=pred_xp),
    )


def _make_draft(xi_ids: list[int], cap_id: int) -> dict[str, DraftSquad]:
    return {
        "shield_floor": DraftSquad(
            profile_name="shield_floor",
            display_title="Option A: The Shield",
            gameweek=16,
            total_cost=98.0,
            starting_xi_ids=xi_ids,
            bench_ids=[12, 13, 14, 15],
            captain_id=cap_id,
            vice_captain_id=xi_ids[1],
            projected_starting_xp=72.0,
        )
    }


def test_retrospective_masks_finishing_variance_without_changing_weights(
    tmp_path: Path,
):
    weights_path = _setup_weights_copy(tmp_path)
    evaluator = RetrospectiveEvaluator(weights_path=weights_path)

    xi = list(range(1, 12))
    players = [_make_player(pid, pred_xp=6.5) for pid in xi]
    drafts = _make_draft(xi, cap_id=1)

    # Players 1 and 2 played 90 mins with 0.80 xG+xA but only got 2 pts (bad luck)
    live_data = {
        "elements": [
            {
                "id": pid,
                "stats": {
                    "minutes": 90,
                    "total_points": 2 if pid in {1, 2} else 6,
                    "expected_goals": "0.65" if pid in {1, 2} else "0.25",
                    "expected_assists": "0.20",
                },
            }
            for pid in xi
        ]
    }

    report = evaluator.evaluate_gameweek(
        gameweek=16,
        players=players,
        drafts=drafts,
        live_event_data=live_data,
        apply_updates=True,
    )

    assert report.applied_weight_deltas == {}
    assert any(
        m.category == ErrorCategory.FINISHING_VARIANCE for m in report.notable_misses
    )
    assert len(report.sandbox_hypotheses) == 1


def test_retrospective_tunes_weights_on_rotation_misses_and_preserves_sum(
    tmp_path: Path,
):
    weights_path = _setup_weights_copy(tmp_path)
    evaluator = RetrospectiveEvaluator(weights_path=weights_path)

    xi = list(range(1, 12))
    players = [_make_player(pid, pred_xp=6.2) for pid in xi]
    drafts = _make_draft(xi, cap_id=1)

    # Players 3 and 4 unexpectedly benched (0 mins) despite 6.2 predicted xP
    live_data = {
        "elements": [
            {
                "id": pid,
                "stats": {
                    "minutes": 0 if pid in {3, 4} else 90,
                    "total_points": 0 if pid in {3, 4} else 6,
                    "expected_goals": "0.0" if pid in {3, 4} else "0.30",
                    "expected_assists": "0.0" if pid in {3, 4} else "0.20",
                },
            }
            for pid in xi
        ]
    }

    report = evaluator.evaluate_gameweek(
        gameweek=16,
        players=players,
        drafts=drafts,
        live_event_data=live_data,
        apply_updates=True,
    )

    assert "risk_parameters.fatigue_decay_factor" in report.applied_weight_deltas
    assert report.applied_weight_deltas["risk_parameters.fatigue_decay_factor"] < 0

    updated_cfg = yaml.safe_load(weights_path.read_text(encoding="utf-8"))
    assert updated_cfg["meta"]["last_updated_gw"] == 16
    assert sum(updated_cfg["xp_weights"].values()) == pytest.approx(1.0, abs=1e-6)
