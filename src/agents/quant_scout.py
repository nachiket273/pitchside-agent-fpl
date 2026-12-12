from __future__ import annotations

import math
from pathlib import Path
from typing import ClassVar

import yaml

from schemas.player_state import InjuryStatus, PlayerState, Position


class QuantScout:
    """Computes calibrated baseline xP distributions (mean, 5-GW horizon, sigma)."""

    _FDR_CS_CURVE: ClassVar[dict[int, float]] = {
        1: 0.45,
        2: 0.36,
        3: 0.28,
        4: 0.20,
        5: 0.13,
    }

    def __init__(self, weights_path: Path = Path("config/weights.yaml")) -> None:
        cfg = yaml.safe_load(weights_path.read_text(encoding="utf-8"))
        self.w: dict[str, float] = cfg["xp_weights"]
        self.risk: dict[str, float] = cfg["risk_parameters"]

    def _calibrated_cs_prob(self, p: PlayerState) -> float:
        """Returns realistic clean-sheet probability grounded in fixture difficulty and table standing."""
        raw_cs = p.quant.implied_cs_prob
        if raw_cs <= 0.0 or raw_cs >= 0.55:
            fdr_int = max(1, min(5, round(p.quant.fixture_difficulty_next_1)))
            base_cs = self._FDR_CS_CURVE[fdr_int]
        else:
            base_cs = max(0.05, min(0.55, raw_cs))

        # Slight defensive adjustment for top-vs-bottom teams (±4% max)
        pos_rank = getattr(p.quant, "team_league_pos", 10)
        def_nudge = 0.96 + ((20 - pos_rank) / 19.0) * 0.08
        return max(0.05, min(0.55, base_cs * def_nudge))

    def _minutes_reliability(self, p: PlayerState) -> float:
        """Damps small-sample xG/xA and ep_next spikes for fringe/low-minute players."""
        if p.status in {
            InjuryStatus.INJURED,
            InjuryStatus.SUSPENDED,
            InjuryStatus.UNAVAILABLE,
        }:
            return 0.0
        avail = (
            (p.chance_of_playing / 100.0) if p.chance_of_playing is not None else 1.0
        )
        recent_mins = p.quant.mins_last_14_days
        if recent_mins >= 120:
            sample_factor = 1.0
        elif recent_mins > 0:
            sample_factor = max(0.35, recent_mins / 150.0)
        else:
            ict_factor = min(1.0, p.quant.ict_index / 65.0)
            eo_floor = 0.75 if p.selected_by_percent >= 5.0 else 0.25
            sample_factor = max(0.20, min(1.0, ict_factor * 0.7 + eo_floor * 0.3))
        return avail * sample_factor

    def score_player(self, p: PlayerState) -> PlayerState:
        """Populates baseline_xp_mean, baseline_xp_horizon, and baseline_xp_sigma."""
        team_ctx = getattr(p, "_team_ctx", {}) or {}
        if team_ctx.get("is_bgw"):
            p.quant.implied_cs_prob = 0.0
            p.quant.baseline_xp_mean = 0.0
            p.quant.baseline_xp_horizon = 0.0
            p.quant.baseline_xp_sigma = 0.0
            return p

        reliability = self._minutes_reliability(p)
        if reliability <= 0.0:
            p.quant.implied_cs_prob = 0.0
            p.quant.baseline_xp_mean = 0.0
            p.quant.baseline_xp_horizon = 0.0
            p.quant.baseline_xp_sigma = 0.0
            return p

        cs_prob = self._calibrated_cs_prob(p)
        p.quant.implied_cs_prob = round(cs_prob, 3)

        goal_pts = {
            Position.GKP: 6.0,
            Position.DEF: 6.0,
            Position.MID: 5.0,
            Position.FWD: 4.0,
        }[p.position]
        cs_pts = {
            Position.GKP: 4.0,
            Position.DEF: 4.0,
            Position.MID: 1.0,
            Position.FWD: 0.0,
        }[p.position]

        expected_gc = max(0.4, (1.0 - cs_prob) * 1.85)
        gc_penalty = (
            0.45 * expected_gc if p.position in {Position.GKP, Position.DEF} else 0.0
        )
        save_pts = 0.85 if p.position == Position.GKP else 0.0
        app_pts = 1.90 if reliability >= 0.85 else 1.45

        fdr_1 = p.quant.fixture_difficulty_next_1
        fdr_5 = p.quant.fixture_difficulty_next_5
        fix_mult_1 = max(0.72, min(1.30, 1.0 + (3.0 - fdr_1) * 0.12))
        fix_mult_5 = max(0.75, min(1.25, 1.0 + (3.0 - fdr_5) * 0.10))

        safe_xg_90 = min(0.95, max(0.0, p.quant.xg_per_90))
        safe_xa_90 = min(0.75, max(0.0, p.quant.xa_per_90))

        pos_rank = getattr(p.quant, "team_league_pos", 10)
        table_nudge = 0.94 + ((20 - pos_rank) / 19.0) * 0.10
        team_form = getattr(p.quant, "team_recent_form", 1.2)
        team_form_mult = max(0.93, min(1.07, 1.0 + (team_form - 1.2) * 0.03))

        set_piece_bonus = (0.35 if p.quant.is_penalty_taker else 0.0) + (
            0.15 if p.quant.is_primary_set_piece else 0.0
        )
        attack_ev = (
            (safe_xg_90 * goal_pts + safe_xa_90 * 3.0 + set_piece_bonus)
            * fix_mult_1
            * table_nudge
            * team_form_mult
        )

        eff_xg = safe_xg_90 * fix_mult_1 * reliability
        eff_xa = safe_xa_90 * fix_mult_1 * reliability
        p.quant.implied_goal_prob = round(min(0.85, 1.0 - math.exp(-eff_xg)), 3)
        p.quant.implied_assist_prob = round(min(0.75, 1.0 - math.exp(-eff_xa)), 3)

        structural_ev = app_pts + (cs_prob * cs_pts) + save_pts - gc_penalty + attack_ev

        clamped_fpl_ep = min(8.5, max(0.0, p.quant.fpl_ep_next))
        w_fpl = self.w.get("w_fpl_ep", 0.30)
        base_mean = round(
            (w_fpl * clamped_fpl_ep + (1.0 - w_fpl) * structural_ev) * reliability,
            2,
        )

        # Apply exact 0.90x fatigue decay when heavy 14-day workload >= 240 mins
        if p.quant.mins_last_14_days >= 240:
            raw_mean = round(base_mean * 0.90, 4)
        else:
            raw_mean = base_mean

        pos_sigma_base = {
            Position.GKP: 1.6,
            Position.DEF: 1.9,
            Position.MID: 2.3,
            Position.FWD: 2.5,
        }[p.position]
        pen_sigma = 0.25 if p.quant.is_penalty_taker else 0.0
        sigma = round(
            (pos_sigma_base + (safe_xg_90 + safe_xa_90) * 1.4 + pen_sigma) * fix_mult_1,
            2,
        )

        horizon_single_gw = raw_mean * (fix_mult_5 / fix_mult_1)

        p.quant.baseline_xp_mean = raw_mean
        p.quant.baseline_xp_horizon = round(horizon_single_gw * 5.0, 2)
        p.quant.baseline_xp_sigma = sigma
        return p

    def score_all(self, players: list[PlayerState]) -> list[PlayerState]:
        """Scores every player in the pool."""
        return [self.score_player(p) for p in players]
