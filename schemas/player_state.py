from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Position(str, Enum):
    """Enum for player positions."""

    GKP = "GKP"
    DEF = "DEF"
    MID = "MID"
    FWD = "FWD"


class InjuryStatus(str, Enum):
    """Enum for player injury status."""

    AVAILABLE = "a"
    DOUBTFUL = "d"
    INJURED = "i"
    SUSPENDED = "s"
    UNAVAILABLE = "u"
    NOT_IN_SQUAD = "n"


# ---------------------------------------------------------------------------
# 1. Quantitative & Contextual Signals (Deterministic Ingestion + Quant Scout)
# ---------------------------------------------------------------------------
class QuantSignals(BaseModel):
    fpl_ep_next: float = Field(ge=0.0, description="Official FPL expected points")
    xg_per_90: float = Field(ge=0.0, default=0.0)
    xa_per_90: float = Field(ge=0.0, default=0.0)
    ict_index: float = Field(ge=0.0, default=0.0)
    form: float = Field(default=0.0)

    # Market & Crowd Wisdom
    implied_goal_prob: float = Field(
        ge=0.0, le=1.0, default=0.0, description="Bookmaker anytime scorer prob"
    )
    implied_assist_prob: float = Field(ge=0.0, le=1.0, default=0.0)
    implied_cs_prob: float = Field(
        ge=0.0, le=1.0, default=0.0, description="Bookmaker team clean sheet prob"
    )
    top_10k_eo: float = Field(
        ge=0.0,
        le=2.0,
        default=0.0,
        description="Effective ownership in Top 10k (0.0 to 2.0 with captaincy)",
    )
    net_transfers_delta: int = Field(
        default=0, description="Net transfers in current GW"
    )

    # Tactical & Fatigue Context
    is_penalty_taker: bool = False
    is_primary_set_piece: bool = False
    mins_last_14_days: int = Field(ge=0, default=0)
    midweek_european_travel: bool = False
    fixture_difficulty_next_1: int = Field(ge=1, le=5, default=3)
    fixture_difficulty_next_5: float = Field(ge=1.0, le=5.0, default=3.0)

    team_league_pos: int = Field(default=10, ge=1, le=20)
    team_recent_form: float = Field(default=1.2, ge=0.0, le=2.0)

    # Computed Baseline Output (Quant Scout)
    baseline_xp_mean: float = Field(
        ge=0.0, default=0.0, description="Next-GW expected points mean"
    )
    baseline_xp_horizon: float = Field(
        ge=0.0, default=0.0, description="5-GW cumulative expected points"
    )
    baseline_xp_sigma: float = Field(
        ge=0.0,
        default=1.5,
        description="Outcome standard deviation for ceiling modeling",
    )


# ---------------------------------------------------------------------------
# 2. Qualitative Modifiers (Local LLM Sentinel Output)
# ---------------------------------------------------------------------------
class QualitativeModifier(BaseModel):
    """Strict schema enforced on the local LLM Qualitative Sentinel."""

    minutes_risk_multiplier: float = Field(
        default=1.0,
        ge=0.0,
        le=1.10,
        description="Multiplier for expected minutes based on presser/injury/rotation news (0.0 = ruled out, 1.0 = nailed)",
    )
    morale_tactical_multiplier: float = Field(
        default=1.0,
        ge=0.80,
        le=1.25,
        description="Bounded modifier for locker room morale, new manager bounce, or tactical mismatch",
    )
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    risk_tags: list[str] = Field(
        default_factory=list,
        description="Short machine tags e.g. ['late_fitness_test', 'new_manager_bounce', 'ucl_fatigue']",
    )
    evidence_summary: str = Field(
        default="No major team news reported.",
        max_length=280,
        description="Concise 1-2 sentence rationale grounded in scraped text",
    )


# ---------------------------------------------------------------------------
# 3. Unified Player State (Written to data/processed/gw_{N}_players.json)
# ---------------------------------------------------------------------------
class PlayerState(BaseModel):
    player_id: int
    web_name: str
    full_name: str
    team_id: int
    team_short: str
    position: Position
    now_cost: float = Field(gt=0.0, description="Price in millions e.g. 12.5")
    status: InjuryStatus = InjuryStatus.AVAILABLE
    chance_of_playing: int = Field(ge=0, le=100, default=100)
    selected_by_percent: float = Field(ge=0.0, le=100.0, default=0.0)

    quant: QuantSignals
    qual: QualitativeModifier = Field(default_factory=QualitativeModifier)

    @property
    def adjusted_xp_mean(self) -> float:
        """Final single-GW expected points after applying qualitative modifiers."""
        if self.status in {
            InjuryStatus.INJURED,
            InjuryStatus.SUSPENDED,
            InjuryStatus.UNAVAILABLE,
        }:
            return 0.0
        raw = (
            self.quant.baseline_xp_mean
            * self.qual.minutes_risk_multiplier
            * self.qual.morale_tactical_multiplier
        )
        return round(raw, 3)

    @property
    def adjusted_xp_ceiling(self) -> float:
        """90th-percentile upside estimate (Mean + 1.28 * Sigma * MinutesMultiplier)."""
        if self.status in {
            InjuryStatus.INJURED,
            InjuryStatus.SUSPENDED,
            InjuryStatus.UNAVAILABLE,
        }:
            return 0.0
        upside = self.adjusted_xp_mean + (
            1.28 * self.quant.baseline_xp_sigma * self.qual.minutes_risk_multiplier
        )
        return round(upside, 3)

    @property
    def adjusted_xp_horizon(self) -> float:
        """5-GW expected points adjusted lightly for persistent morale/tactical shifts."""
        if self.status in {
            InjuryStatus.INJURED,
            InjuryStatus.SUSPENDED,
            InjuryStatus.UNAVAILABLE,
        }:
            return 0.0
        # Regress single-week morale boost 50% toward 1.0 over a 5-GW horizon
        horizon_morale = 1.0 + 0.5 * (self.qual.morale_tactical_multiplier - 1.0)
        return round(self.quant.baseline_xp_horizon * horizon_morale, 3)


# ---------------------------------------------------------------------------
# 4. Solver Output & Draft Portfolio Schema
# ---------------------------------------------------------------------------
class DraftSquad(BaseModel):
    profile_name: Literal["shield_floor", "spear_ceiling", "horizon_value"]
    display_title: str
    gameweek: int
    total_cost: float = Field(gt=0.0, le=120.0, description="Total squad cost in £m")
    starting_xi_ids: list[int] = Field(min_length=11, max_length=11)
    bench_ids: list[int] = Field(min_length=4, max_length=4)
    captain_id: int
    vice_captain_id: int
    projected_starting_xp: float
    narrative_report: str = ""
    max_budget: float = Field(default=100.0, gt=0.0, le=120.0)

    @model_validator(mode="after")
    def _check_budget_cap(self) -> DraftSquad:
        if self.total_cost > self.max_budget + 1e-6:
            raise ValueError(
                f"DraftSquad total_cost £{self.total_cost:.1f}m exceeds max_budget £{self.max_budget:.1f}m"
            )
        return self

    @field_validator("captain_id", "vice_captain_id")
    @classmethod
    def captain_must_start(cls, v: int, info) -> int:
        if "starting_xi_ids" in info.data and v not in info.data["starting_xi_ids"]:
            raise ValueError("Captain and Vice-Captain must be in the Starting XI.")
        return v


# ---------------------------------------------------------------------------
# 5. Post-GW Retrospective Attribution Schema
# ---------------------------------------------------------------------------
class ErrorCategory(str, Enum):
    ACCURATE = "accurate"
    FINISHING_VARIANCE = (
        "finishing_variance"  # Noise: High xG/xA, low return -> DO NOT TUNE
    )
    MINUTES_ROTATION = (
        "minutes_rotation"  # Signal miss: Unexpected benching -> TUNE FATIGUE/PRESSER
    )
    TACTICAL_MORALE = (
        "tactical_morale"  # Signal miss: Systemic collapse -> TUNE MORALE/ODDS
    )


class PlayerRetrospective(BaseModel):
    player_id: int
    web_name: str
    predicted_xp: float
    actual_points: int
    actual_minutes: int
    actual_xg_plus_xa: float
    error_delta: float
    category: ErrorCategory
    attribution_note: str


class RetrospectiveReport(BaseModel):
    gameweek: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    squad_results: dict[
        str, dict[str, float]
    ]  # e.g. {"shield_floor": {"predicted": 64.2, "actual": 58.0}}
    notable_misses: list[PlayerRetrospective]
    applied_weight_deltas: dict[str, float]
    sandbox_hypotheses: list[str]


ChipName = Literal["none", "wildcard", "free_hit", "triple_captain", "bench_boost"]


class OwnedPlayer(BaseModel):
    player_id: int
    selling_price: float = Field(
        gt=0.0, description="Your actual FPL selling price in £m"
    )


class MyTeamConfig(BaseModel):
    manager_id: int = 0
    gameweek: int
    squad: list[OwnedPlayer] = Field(min_length=15, max_length=15)
    bank: float = Field(ge=0.0)
    free_transfers: int = Field(ge=1, le=5, default=1)
    max_hits_allowed: int = Field(ge=0, le=3, default=2)
    chips_available: dict[str, bool] = Field(
        default_factory=lambda: {
            "wildcard": False,
            "free_hit": False,
            "triple_captain": False,
            "bench_boost": False,
        }
    )
    chip_thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "triple_captain_min_gain": 9.0,
            "bench_boost_min_gain": 12.0,
            "free_hit_min_gain": 14.0,
            "wildcard_min_5gw_gain": 22.0,
        }
    )


class TransferMove(BaseModel):
    out_player_id: int
    out_web_name: str
    out_selling_price: float
    in_player_id: int
    in_web_name: str
    in_cost: float
    xp_gain_next_1: float
    xp_gain_next_5: float


class TransferActionPlan(BaseModel):
    plan_label: str
    transfers_used: int
    hits_taken: int
    point_hit_cost: int
    moves: list[TransferMove]
    resulting_squad: DraftSquad
    remaining_bank: float
    net_xp_next_1: float
    net_xp_next_5: float


class ManagerActionBriefing(BaseModel):
    gameweek: int
    recommended_chip: ChipName
    chip_rationale: str
    selected_plan_label: str
    hold_plan: TransferActionPlan
    free_transfer_plan: TransferActionPlan
    hit_transfer_plan: TransferActionPlan | None = None
    chip_three_drafts: dict[str, DraftSquad] | None = None
