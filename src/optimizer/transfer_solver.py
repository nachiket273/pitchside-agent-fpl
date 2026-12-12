from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp

from schemas.player_state import (
    ChipName,
    DraftSquad,
    ManagerActionBriefing,
    MyTeamConfig,
    PlayerState,
    Position,
    TransferActionPlan,
    TransferMove,
)
from src.optimizer.milp_solver import MILPSquadOptimizer


class TransferAndChipOptimizer:
    """Solves optimal transfers, optional -4/-8 hits, and chip triggers for an existing squad."""

    def __init__(
        self, profiles_path: Path = Path("config/solver_profiles.yaml")
    ) -> None:
        self.base_optimizer = MILPSquadOptimizer(profiles_path=profiles_path)
        cfg = yaml.safe_load(profiles_path.read_text(encoding="utf-8"))
        self.constraints: dict[str, Any] = cfg["squad_constraints"]

    def _diagnose_hold_infeasibility(
        self, owned_players: list[PlayerState], owned_ids: set[int]
    ) -> str:
        """Identifies exact squad rule violations if a 0-transfer Hold cannot be solved."""
        reasons: list[str] = []
        if len(owned_players) < 15:
            missing = sorted(owned_ids - {p.player_id for p in owned_players})
            reasons.append(f"missing player IDs in active pool: {missing}")

        pos_counts = Counter(p.position.value for p in owned_players)
        expected_pos = {k: int(v) for k, v in self.constraints["positions"].items()}
        if dict(pos_counts) != expected_pos:
            reasons.append(
                f"position counts {dict(pos_counts)} != required {expected_pos}"
            )

        max_club = int(self.constraints["max_per_club"])
        club_counts = Counter(p.team_short for p in owned_players)
        over_club = {club: cnt for club, cnt in club_counts.items() if cnt > max_club}
        if over_club:
            reasons.append(f"exceeds max {max_club} players per club: {over_club}")

        return "; ".join(reasons) if reasons else "unknown constraint conflict"

    def _solve_constrained_transfer_plan(
        self,
        players: list[PlayerState],
        team_cfg: MyTeamConfig,
        max_transfers: int,
        plan_label: str,
        horizon_blend: float = 0.35,
    ) -> TransferActionPlan:
        """Solves the MILP maximizing (1 - blend)*1GW_xP + blend*(5GW_xP/5) - 4*hits."""
        live_price_map = {p.player_id: p.now_cost for p in players}
        owned_map = {
            item.player_id: min(
                item.selling_price,
                live_price_map.get(item.player_id, item.selling_price),
            )
            for item in team_cfg.squad
        }

        # owned_map = {item.player_id: item.selling_price for item in team_cfg.squad}
        owned_ids = set(owned_map.keys())

        # Include all owned players plus top 45 scorers and 15 cheapest per position
        eligible = [
            p
            for p in players
            if p.player_id in owned_ids
            or p.adjusted_xp_mean > 0.0
            or p.adjusted_xp_horizon > 0.0
        ]
        kept_ids: set[int] = set(owned_ids)
        for pos_enum in Position:
            pos_group = [p for p in eligible if p.position == pos_enum]
            top_by_score = sorted(
                pos_group,
                key=lambda p: (
                    (1.0 - horizon_blend) * p.adjusted_xp_mean
                    + horizon_blend * (p.adjusted_xp_horizon / 5.0)
                ),
                reverse=True,
            )[:45]
            cheapest = sorted(pos_group, key=lambda p: p.now_cost)[:15]
            kept_ids.update(p.player_id for p in top_by_score)
            kept_ids.update(p.player_id for p in cheapest)

        pool = [p for p in eligible if p.player_id in kept_ids]
        n = len(pool)
        owned_players = [p for p in pool if p.player_id in owned_ids]
        owned_in_pool = len(owned_players)

        # Effective acquisition cost: selling_price if already owned, else live market price
        eff_costs = np.array(
            [owned_map.get(p.player_id, p.now_cost) for p in pool],
            dtype=float,
        )
        # Add 1e-4 epsilon to prevent IEEE-754 float rounding from blocking 0-transfer holds
        total_available_funds = round(sum(owned_map.values()) + team_cfg.bank, 2) + 1e-4

        # Blended single-GW + 5-GW per-week objective so transfers respect medium-term fixtures
        blended_scores = np.array(
            [
                (1.0 - horizon_blend) * p.adjusted_xp_mean
                + horizon_blend * (p.adjusted_xp_horizon / 5.0)
                for p in pool
            ],
            dtype=float,
        )
        bench_weight = 0.12

        # Decision vector z of length 3*n + 1:
        # [0 : n]     -> x_i (in 15-man squad)
        # [n : 2*n]   -> s_i (in Starting XI)
        # [2*n : 3*n] -> c_i (Captain)
        # [3*n]       -> h   (number of paid hits taken, integer >= 0)
        c_obj = np.zeros(3 * n + 1)
        c_obj[:n] = -bench_weight * blended_scores
        c_obj[n : 2 * n] = -(1.0 - bench_weight) * blended_scores
        c_obj[2 * n : 3 * n] = -1.0 * blended_scores
        c_obj[3 * n] = 4.0  # +4.0 minimization cost = -4.0 point penalty per hit

        rows: list[np.ndarray] = []
        lbs: list[float] = []
        ubs: list[float] = []

        def add_constraint(row: np.ndarray, lb: float, ub: float) -> None:
            rows.append(row)
            lbs.append(lb)
            ubs.append(ub)

        # 1. Nesting: s_i <= x_i and c_i <= s_i
        for i in range(n):
            r_sx = np.zeros(3 * n + 1)
            r_sx[i] = -1.0
            r_sx[n + i] = 1.0
            add_constraint(r_sx, -np.inf, 0.0)

            r_cs = np.zeros(3 * n + 1)
            r_cs[n + i] = -1.0
            r_cs[2 * n + i] = 1.0
            add_constraint(r_cs, -np.inf, 0.0)

        # 2. Squad size = 15, Starting XI = 11, Captain = 1
        r_sq = np.zeros(3 * n + 1)
        r_sq[:n] = 1.0
        add_constraint(r_sq, 15.0, 15.0)

        r_st = np.zeros(3 * n + 1)
        r_st[n : 2 * n] = 1.0
        add_constraint(r_st, 11.0, 11.0)

        r_cap = np.zeros(3 * n + 1)
        r_cap[2 * n : 3 * n] = 1.0
        add_constraint(r_cap, 1.0, 1.0)

        # 3. Budget constraint against total selling value + bank
        r_bud = np.zeros(3 * n + 1)
        r_bud[:n] = eff_costs
        add_constraint(r_bud, -np.inf, total_available_funds)

        # 4. Positional quotas (2 GKP, 5 DEF, 5 MID, 3 FWD)
        for pos_str, quota in self.constraints["positions"].items():
            pos_enum = Position(pos_str)
            r_pos = np.zeros(3 * n + 1)
            for i, p in enumerate(pool):
                if p.position == pos_enum:
                    r_pos[i] = 1.0
            add_constraint(r_pos, float(quota), float(quota))

        # 5. Starting XI formation limits
        formation_bounds: dict[Position, tuple[float, float]] = {
            Position.GKP: (1.0, 1.0),
            Position.DEF: (3.0, 5.0),
            Position.MID: (2.0, 5.0),
            Position.FWD: (1.0, 3.0),
        }
        for pos_enum, (lb, ub) in formation_bounds.items():
            r_xi = np.zeros(3 * n + 1)
            for i, p in enumerate(pool):
                if p.position == pos_enum:
                    r_xi[n + i] = 1.0
            add_constraint(r_xi, lb, ub)

        # 6. Max 3 players per club
        max_per_club = int(self.constraints["max_per_club"])
        for tid in {p.team_id for p in pool}:
            r_club = np.zeros(3 * n + 1)
            for i, p in enumerate(pool):
                if p.team_id == tid:
                    r_club[i] = 1.0
            add_constraint(r_club, -np.inf, float(max_per_club))

        # 7. Transfer count: transfers_made = 15 - sum_{i in owned} x_i <= max_transfers
        min_retained = max(0, 15 - max_transfers)
        if min_retained > owned_in_pool:
            detail = self._diagnose_hold_infeasibility(owned_players, owned_ids)
            raise RuntimeError(
                f"Transfer MILP failed for {plan_label}: cannot retain {min_retained} owned players "
                f"({detail})."
            )

        r_trans = np.zeros(3 * n + 1)
        for i, p in enumerate(pool):
            if p.player_id in owned_ids:
                r_trans[i] = 1.0
        add_constraint(r_trans, float(min_retained), float(owned_in_pool))

        # 8. Paid hits link: (15 - sum_{i in owned} x_i) - free_transfers <= h
        r_hits = np.zeros(3 * n + 1)
        for i, p in enumerate(pool):
            if p.player_id in owned_ids:
                r_hits[i] = -1.0
        r_hits[3 * n] = -1.0
        add_constraint(r_hits, -np.inf, float(team_cfg.free_transfers - 15))

        max_hits = max(0, max_transfers - team_cfg.free_transfers)
        lb_vec = np.zeros(3 * n + 1)
        ub_vec = np.ones(3 * n + 1)
        ub_vec[3 * n] = float(max_hits)

        res = milp(
            c=c_obj,
            integrality=np.ones(3 * n + 1),
            bounds=Bounds(lb_vec, ub_vec),
            constraints=LinearConstraint(np.vstack(rows), lbs, ubs),
            options={"time_limit": 8.0, "mip_rel_gap": 0.005},
        )
        if res.x is None:
            diag = (
                f" ({self._diagnose_hold_infeasibility(owned_players, owned_ids)})"
                if max_transfers == 0
                else ""
            )
            raise RuntimeError(
                f"Transfer MILP failed for {plan_label}: {res.message}{diag}"
            )

        sol = np.rint(res.x).astype(int)
        x_sol = sol[:n]
        s_sol = sol[n : 2 * n]
        c_sol = sol[2 * n : 3 * n]
        hits_taken = int(sol[3 * n])

        selected_squad = [pool[i] for i in range(n) if x_sol[i] == 1]
        starting_xi = [pool[i] for i in range(n) if s_sol[i] == 1]
        bench = [pool[i] for i in range(n) if x_sol[i] == 1 and s_sol[i] == 0]
        bench.sort(
            key=lambda p: (0 if p.position == Position.GKP else 1, -p.adjusted_xp_mean)
        )

        captain = pool[int(np.argmax(c_sol))]
        vice_candidates = [p for p in starting_xi if p.player_id != captain.player_id]
        vice_captain = max(vice_candidates, key=lambda p: p.adjusted_xp_mean)

        new_ids = {p.player_id for p in selected_squad}
        sold_players = [p for p in pool if p.player_id in (owned_ids - new_ids)]
        bought_players = [
            p for p in selected_squad if p.player_id in (new_ids - owned_ids)
        ]

        # Pair outgoing and incoming players by position for readable transfer moves
        sold_sorted = sorted(sold_players, key=lambda p: (p.position.value, p.now_cost))
        bought_sorted = sorted(
            bought_players, key=lambda p: (p.position.value, p.now_cost)
        )

        moves = [
            TransferMove(
                out_player_id=out_p.player_id,
                out_web_name=out_p.web_name,
                out_selling_price=owned_map[out_p.player_id],
                in_player_id=in_p.player_id,
                in_web_name=in_p.web_name,
                in_cost=in_p.now_cost,
                xp_gain_next_1=round(in_p.adjusted_xp_mean - out_p.adjusted_xp_mean, 2),
                xp_gain_next_5=round(
                    in_p.adjusted_xp_horizon - out_p.adjusted_xp_horizon, 2
                ),
            )
            for out_p, in_p in zip(sold_sorted, bought_sorted, strict=True)
        ]

        spent_eff = sum(owned_map.get(p.player_id, p.now_cost) for p in selected_squad)
        rem_bank = round(max(0.0, (total_available_funds - 1e-4) - spent_eff), 1)
        hit_cost = hits_taken * 4

        raw_xi_xp_1 = (
            sum(p.adjusted_xp_mean for p in starting_xi) + captain.adjusted_xp_mean
        )
        raw_sq_xp_5 = sum(p.adjusted_xp_horizon for p in selected_squad)
        raw_total_cost = round(sum(p.now_cost for p in selected_squad), 1)

        draft_sq = DraftSquad(
            profile_name="shield_floor",
            display_title=plan_label,
            gameweek=team_cfg.gameweek,
            total_cost=raw_total_cost,
            max_budget=max(100.0, raw_total_cost),
            starting_xi_ids=[p.player_id for p in starting_xi],
            bench_ids=[p.player_id for p in bench],
            captain_id=captain.player_id,
            vice_captain_id=vice_captain.player_id,
            projected_starting_xp=round(raw_xi_xp_1, 2),
        )

        return TransferActionPlan(
            plan_label=plan_label,
            transfers_used=len(moves),
            hits_taken=hits_taken,
            point_hit_cost=hit_cost,
            moves=moves,
            resulting_squad=draft_sq,
            remaining_bank=rem_bank,
            net_xp_next_1=round(raw_xi_xp_1 - hit_cost, 2),
            net_xp_next_5=round(raw_sq_xp_5 - hit_cost, 2),
        )

    def evaluate_manager_options(
        self,
        players: list[PlayerState],
        team_cfg: MyTeamConfig,
        force_chip: ChipName | None = None,
    ) -> ManagerActionBriefing:
        """Evaluates Hold, Free Transfers, -4/-8 Hit options, and optimal Chip deployment."""
        player_map = {p.player_id: p for p in players}
        total_squad_budget = round(
            sum(item.selling_price for item in team_cfg.squad) + team_cfg.bank, 1
        )

        # 1. Hold Plan (0 transfers)
        hold_plan = self._solve_constrained_transfer_plan(
            players=players,
            team_cfg=team_cfg,
            max_transfers=0,
            plan_label="Hold & Roll Transfer (0 Transfers)",
        )

        # 2. Free Transfer Plan (up to free_transfers, 0 hits)
        ft_plan = self._solve_constrained_transfer_plan(
            players=players,
            team_cfg=team_cfg,
            max_transfers=team_cfg.free_transfers,
            plan_label=f"Free Transfer Plan (Up to {team_cfg.free_transfers} FT, 0 Hit)",
        )

        # 3. Optional Hit Plan (-4 / -8)
        hit_plan: TransferActionPlan | None = None
        if team_cfg.max_hits_allowed > 0:
            candidate_hit = self._solve_constrained_transfer_plan(
                players=players,
                team_cfg=team_cfg,
                max_transfers=team_cfg.free_transfers + team_cfg.max_hits_allowed,
                plan_label=f"Aggressive Hit Plan (Up to -{team_cfg.max_hits_allowed * 4} pts)",
            )
            if (
                candidate_hit.hits_taken > 0
                and candidate_hit.net_xp_next_1 > ft_plan.net_xp_next_1
            ):
                hit_plan = candidate_hit

        best_transfer_plan = (
            hit_plan
            if (
                hit_plan is not None
                and hit_plan.net_xp_next_1 > ft_plan.net_xp_next_1 + 1.5
            )
            else ft_plan
        )

        # 4. Evaluate Remaining Chips against thresholds
        thresholds = team_cfg.chip_thresholds
        chips = team_cfg.chips_available
        best_sq = best_transfer_plan.resulting_squad

        cap_player = player_map[best_sq.captain_id]
        tc_gain = round(cap_player.adjusted_xp_mean, 2)
        bb_gain = round(
            sum(player_map[pid].adjusted_xp_mean for pid in best_sq.bench_ids), 2
        )

        # Solve 3 full-squad drafts using your actual squad selling value + bank
        three_drafts = self.base_optimizer.solve_all_profiles(
            players=players,
            gameweek=team_cfg.gameweek,
            budget_override=total_squad_budget,
        )
        fh_gain = round(
            three_drafts["spear_ceiling"].projected_starting_xp
            - best_transfer_plan.net_xp_next_1,
            2,
        )
        wc_5gw_xp = sum(
            player_map[pid].adjusted_xp_horizon
            for pid in (
                three_drafts["horizon_value"].starting_xi_ids
                + three_drafts["horizon_value"].bench_ids
            )
        )
        wc_5gw_gain = round(wc_5gw_xp - best_transfer_plan.net_xp_next_5, 2)

        recommended_chip: ChipName = "none"
        chip_rationale = "No chip clears its expected-value threshold this week; save chips for Double/Blank Gameweeks."
        include_three_drafts = False

        if force_chip and force_chip != "none":
            recommended_chip = force_chip
            chip_rationale = f"Forced evaluation of {force_chip.upper()} chip."
            include_three_drafts = force_chip in {"wildcard", "free_hit"}
        else:
            chip_gains: list[tuple[ChipName, float, str]] = []
            if chips.get("triple_captain") and tc_gain >= thresholds.get(
                "triple_captain_min_gain", 9.0
            ):
                chip_gains.append(
                    (
                        "triple_captain",
                        tc_gain,
                        f"Triple Captain on {cap_player.web_name} adds +{tc_gain:.2f} expected points.",
                    )
                )
            if chips.get("bench_boost") and bb_gain >= thresholds.get(
                "bench_boost_min_gain", 12.0
            ):
                chip_gains.append(
                    (
                        "bench_boost",
                        bb_gain,
                        f"Bench Boost adds +{bb_gain:.2f} xP across your 4 bench players.",
                    )
                )
            if chips.get("free_hit") and fh_gain >= thresholds.get(
                "free_hit_min_gain", 14.0
            ):
                chip_gains.append(
                    (
                        "free_hit",
                        fh_gain,
                        f"Free Hit unlocks +{fh_gain:.2f} single-GW xP over your best transfer plan.",
                    )
                )
            if chips.get("wildcard") and wc_5gw_gain >= thresholds.get(
                "wildcard_min_5gw_gain", 22.0
            ):
                chip_gains.append(
                    (
                        "wildcard",
                        wc_5gw_gain / 2.0,
                        f"Wildcard restructures your squad for +{wc_5gw_gain:.1f} xP over the next 5 Gameweeks.",
                    )
                )

            if chip_gains:
                recommended_chip, _, chip_rationale = max(
                    chip_gains, key=lambda x: x[1]
                )
                include_three_drafts = recommended_chip in {"wildcard", "free_hit"}

        return ManagerActionBriefing(
            gameweek=team_cfg.gameweek,
            recommended_chip=recommended_chip,
            chip_rationale=chip_rationale,
            selected_plan_label=best_transfer_plan.plan_label,
            hold_plan=hold_plan,
            free_transfer_plan=ft_plan,
            hit_transfer_plan=hit_plan,
            chip_three_drafts=three_drafts if include_three_drafts else None,
        )
