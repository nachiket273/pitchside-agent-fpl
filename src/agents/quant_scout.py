from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from schemas.player_state import PlayerState, Position

GOAL_POINTS: dict[Position, float] = {
    Position.GKP: 10.0,
    Position.DEF: 6.0,
    Position.MID: 5.0,
    Position.FWD: 4.0,
}
ASSIST_POINTS = 3.0
CS_POINTS: dict[Position, float] = {
    Position.GKP: 4.0,
    Position.DEF: 4.0,
    Position.MID: 1.0,
    Position.FWD: 0.0,
}


class QuantScout:
    """Computes baseline expected points (mean, 5-GW horizon, and sigma) from weights.yaml."""

    def __init__(self, weights_path: Path = Path("config/weights.yaml")) -> None:
        self.weights_path = weights_path
        self.reload_weights()

    def reload_weights(self) -> None:
        cfg = yaml.safe_load(self.weights_path.read_text())
        self.w = cfg["xp_weights"]
        self.risk = cfg["risk_parameters"]

    @staticmethod
    def _estimate_matchup_probabilities(
        player: PlayerState, team_ctx: dict[str, Any]
    ) -> tuple[float, float, float]:
        """Uses a Poisson strength-ratio model to estimate goal, assist, and clean-sheet probs."""
        if team_ctx.get("is_bgw"):
            return 0.0, 0.0, 0.0

        is_home = team_ctx.get("next_1_is_home", True)
        home_boost = 1.12 if is_home else 0.90
        dgw_factor = 1.85 if team_ctx.get("is_dgw") else 1.0

        opp_def_ratio = team_ctx.get("next_1_opp_def", 1150) / 1150.0
        opp_att_ratio = team_ctx.get("next_1_opp_att", 1150) / 1150.0

        lambda_g = player.quant.xg_per_90 * opp_def_ratio * home_boost * dgw_factor
        lambda_a = player.quant.xa_per_90 * opp_def_ratio * home_boost * dgw_factor

        goal_prob = min(0.85, max(0.0, 1.0 - math.exp(-lambda_g)))
        assist_prob = min(0.75, max(0.0, 1.0 - math.exp(-lambda_a)))

        league_avg_goals = 1.35
        own_def = (
            team_ctx.get("strength_def_home", 1150)
            if is_home
            else team_ctx.get("strength_def_away", 1150)
        )
        own_def_ratio = 1150.0 / max(800.0, float(own_def))
        expected_conceded = (
            league_avg_goals
            * opp_att_ratio
            * own_def_ratio
            * (0.88 if is_home else 1.12)
        )
        cs_prob = min(0.65, max(0.05, math.exp(-expected_conceded)))

        return round(goal_prob, 3), round(assist_prob, 3), round(cs_prob, 3)

    def score_player(self, player: PlayerState) -> PlayerState:
        """Populates implied probabilities and computes baseline xP distribution."""
        team_ctx: dict[str, Any] = getattr(
            player,
            "_team_ctx",
            {
                "next_1_is_home": True,
                "next_1_opp_def": 1150,
                "next_1_opp_att": 1150,
                "strength_def_home": 1150,
                "strength_def_away": 1150,
                "is_bgw": False,
                "is_dgw": False,
            },
        )

        if team_ctx.get("is_bgw"):
            player.quant.baseline_xp_mean = 0.0
            player.quant.baseline_xp_horizon = 0.0
            player.quant.baseline_xp_sigma = 0.0
            return player

        goal_prob, assist_prob, cs_prob = self._estimate_matchup_probabilities(
            player, team_ctx
        )
        player.quant.implied_goal_prob = goal_prob
        player.quant.implied_assist_prob = assist_prob
        player.quant.implied_cs_prob = cs_prob

        pos = player.position
        appearance_pts = 2.0 if player.chance_of_playing >= 75 else 1.0

        # 1. Market-implied expected points
        xp_market = (
            appearance_pts
            + (goal_prob * GOAL_POINTS[pos])
            + (assist_prob * ASSIST_POINTS)
            + (cs_prob * CS_POINTS[pos])
        )

        # 2. Rolling xG + xA expected points
        xp_xg_xa = (
            appearance_pts
            + (player.quant.xg_per_90 * GOAL_POINTS[pos])
            + (player.quant.xa_per_90 * ASSIST_POINTS)
            + (cs_prob * CS_POINTS[pos])
        )

        # 3. Official FPL ep_next
        xp_fpl = player.quant.fpl_ep_next

        # 4. Fixture difficulty scalar (FDR 1 -> 1.25x, FDR 3 -> 1.0x, FDR 5 -> 0.75x)
        fdr_scalar = 1.0 + (3 - player.quant.fixture_difficulty_next_1) * 0.125
        xp_fixture = appearance_pts * fdr_scalar * 1.8

        # 5. Set-piece & penalty bonus
        set_piece_bonus = (0.85 if player.quant.is_penalty_taker else 0.0) + (
            0.35 if player.quant.is_primary_set_piece else 0.0
        )
        xp_set_piece = appearance_pts + set_piece_bonus * 2.5

        raw_mean = (
            self.w["w_market_odds"] * xp_market
            + self.w["w_rolling_xg_xa"] * xp_xg_xa
            + self.w["w_fpl_ep"] * xp_fpl
            + self.w["w_fixture_difficulty"] * xp_fixture
            + self.w["w_set_pieces"] * xp_set_piece
        )

        if player.quant.mins_last_14_days > self.risk["fatigue_minutes_threshold"]:
            raw_mean *= self.risk["fatigue_decay_factor"]
        if player.quant.midweek_european_travel:
            raw_mean *= self.risk["ucl_travel_penalty"]

        availability_factor = player.chance_of_playing / 100.0
        baseline_mean = round(max(0.0, raw_mean * availability_factor), 3)

        fdr5_scalar = 1.0 + (3.0 - player.quant.fixture_difficulty_next_5) * 0.10
        baseline_horizon = round(baseline_mean * 5.0 * fdr5_scalar, 3)

        pos_volatility = {
            Position.GKP: 1.4,
            Position.DEF: 1.8,
            Position.MID: 2.1,
            Position.FWD: 2.3,
        }[pos]
        sigma = round(
            pos_volatility * (1.15 if player.quant.is_penalty_taker else 1.0), 3
        )

        player.quant.baseline_xp_mean = baseline_mean
        player.quant.baseline_xp_horizon = baseline_horizon
        player.quant.baseline_xp_sigma = sigma
        return player

    def score_all(self, players: list[PlayerState]) -> list[PlayerState]:
        return [self.score_player(p) for p in players]
