from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from schemas.player_state import (
    DraftSquad,
    InjuryStatus,
    PlayerState,
    Position,
    QualitativeModifier,
    QuantSignals,
)


@pytest.fixture
def base_quant() -> QuantSignals:
    return QuantSignals(
        fpl_ep_next=6.2,
        xg_per_90=0.68,
        xa_per_90=0.22,
        ict_index=115.4,
        form=7.5,
        implied_goal_prob=0.52,
        implied_assist_prob=0.24,
        implied_cs_prob=0.38,
        top_10k_eo=1.45,
        net_transfers_delta=120000,
        is_penalty_taker=True,
        is_primary_set_piece=False,
        mins_last_14_days=180,
        midweek_european_travel=False,
        fixture_difficulty_next_1=2,
        fixture_difficulty_next_5=2.4,
        baseline_xp_mean=6.5,
        baseline_xp_horizon=31.0,
        baseline_xp_sigma=2.0,
    )


@pytest.fixture
def sample_player(base_quant: QuantSignals) -> PlayerState:
    return PlayerState(
        player_id=328,
        web_name="Salah",
        full_name="Mohamed Salah",
        team_id=12,
        team_short="LIV",
        position=Position.MID,
        now_cost=13.0,
        status=InjuryStatus.AVAILABLE,
        chance_of_playing=100,
        selected_by_percent=58.4,
        quant=base_quant,
    )


# ---------------------------------------------------------------------------
# 1. QualitativeModifier Bounds Tests (LLM Guardrails)
# ---------------------------------------------------------------------------
def test_qualitative_modifier_defaults():
    mod = QualitativeModifier()
    assert mod.minutes_risk_multiplier == 1.0
    assert mod.morale_tactical_multiplier == 1.0
    assert mod.risk_tags == []


@pytest.mark.parametrize("invalid_minutes", [-0.1, 1.15, 2.0])
def test_qualitative_modifier_rejects_out_of_bounds_minutes(invalid_minutes: float):
    with pytest.raises(ValidationError):
        QualitativeModifier(minutes_risk_multiplier=invalid_minutes)


@pytest.mark.parametrize("invalid_morale", [0.75, 1.30, -1.0])
def test_qualitative_modifier_rejects_out_of_bounds_morale(invalid_morale: float):
    with pytest.raises(ValidationError):
        QualitativeModifier(morale_tactical_multiplier=invalid_morale)


def test_qualitative_modifier_rejects_overlong_summary():
    with pytest.raises(ValidationError):
        QualitativeModifier(evidence_summary="x" * 281)


# ---------------------------------------------------------------------------
# 2. PlayerState Computed xP Properties
# ---------------------------------------------------------------------------
def test_player_adjusted_xp_calculations(sample_player: PlayerState):
    sample_player.qual = QualitativeModifier(
        minutes_risk_multiplier=0.90,
        morale_tactical_multiplier=1.10,
        confidence=0.85,
        risk_tags=["new_manager_bounce"],
        evidence_summary="Strong home press conference energy; slight rotation watch.",
    )

    # Mean: 6.5 * 0.90 * 1.10 = 6.435
    assert sample_player.adjusted_xp_mean == pytest.approx(6.435, rel=1e-3)

    # Ceiling: 6.435 + (1.28 * 2.0 * 0.90) = 6.435 + 2.304 = 8.739
    assert sample_player.adjusted_xp_ceiling == pytest.approx(8.739, rel=1e-3)

    # Horizon: 31.0 * (1.0 + 0.5 * (1.10 - 1.0)) = 31.0 * 1.05 = 32.55
    assert sample_player.adjusted_xp_horizon == pytest.approx(32.55, rel=1e-3)


@pytest.mark.parametrize(
    "unavailable_status",
    [InjuryStatus.INJURED, InjuryStatus.SUSPENDED, InjuryStatus.UNAVAILABLE],
)
def test_unavailable_player_zeroes_all_xp(
    sample_player: PlayerState, unavailable_status: InjuryStatus
):
    sample_player.status = unavailable_status
    assert sample_player.adjusted_xp_mean == 0.0
    assert sample_player.adjusted_xp_ceiling == 0.0
    assert sample_player.adjusted_xp_horizon == 0.0


def test_doubtful_player_retains_scaled_xp(sample_player: PlayerState):
    sample_player.status = InjuryStatus.DOUBTFUL
    sample_player.qual.minutes_risk_multiplier = 0.50
    assert sample_player.adjusted_xp_mean == pytest.approx(3.25, rel=1e-3)


# ---------------------------------------------------------------------------
# 3. DraftSquad Structural & Captaincy Validators
# ---------------------------------------------------------------------------
def test_valid_draft_squad():
    squad = DraftSquad(
        profile_name="shield_floor",
        display_title="Option A: The Shield",
        gameweek=16,
        total_cost=99.5,
        starting_xi_ids=list(range(1, 12)),
        bench_ids=[12, 13, 14, 15],
        captain_id=10,
        vice_captain_id=11,
        projected_starting_xp=68.4,
    )
    assert len(squad.starting_xi_ids) == 11
    assert len(squad.bench_ids) == 4


def test_draft_squad_rejects_benched_captain():
    with pytest.raises(ValidationError, match="Starting XI"):
        DraftSquad(
            profile_name="spear_ceiling",
            display_title="Option B: The Spear",
            gameweek=16,
            total_cost=99.0,
            starting_xi_ids=list(range(1, 12)),
            bench_ids=[12, 13, 14, 15],
            captain_id=12,  # On the bench -> must fail
            vice_captain_id=11,
            projected_starting_xp=74.2,
        )


def test_draft_squad_rejects_over_budget():
    with pytest.raises(ValidationError):
        DraftSquad(
            profile_name="horizon_value",
            display_title="Option C: The Horizon",
            gameweek=16,
            total_cost=100.5,  # Exceeds 100.0m limit
            starting_xi_ids=list(range(1, 12)),
            bench_ids=[12, 13, 14, 15],
            captain_id=1,
            vice_captain_id=2,
            projected_starting_xp=65.0,
        )


# ---------------------------------------------------------------------------
# 4. Configuration Integrity Tests
# ---------------------------------------------------------------------------
def test_weights_yaml_sums_to_one():
    weights_path = Path("config/weights.yaml")
    if not weights_path.exists():
        pytest.skip("config/weights.yaml not created yet")

    data = yaml.safe_load(weights_path.read_text())
    xp_weights = data["xp_weights"]
    assert sum(xp_weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < data["meta"]["learning_rate"] <= 0.10


def test_solver_profiles_yaml_valid():
    profiles_path = Path("config/solver_profiles.yaml")
    if not profiles_path.exists():
        pytest.skip("config/solver_profiles.yaml not created yet")

    data = yaml.safe_load(profiles_path.read_text())
    assert sum(data["squad_constraints"]["positions"].values()) == 15
    for formation in data["squad_constraints"]["valid_formations"]:
        assert sum(formation) == 11
        assert formation[0] == 1  # Exactly 1 GKP
