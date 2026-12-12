from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp

from schemas.player_state import DraftSquad, PlayerState, Position

ProfileKey = Literal["shield_floor", "spear_ceiling", "horizon_value"]


class MILPSquadOptimizer:
    """Solves exact Mixed-Integer Linear Programs (via SciPy HiGHS) for the 3 FPL draft profiles."""

    def __init__(
        self, profiles_path: Path = Path("config/solver_profiles.yaml")
    ) -> None:
        cfg = yaml.safe_load(profiles_path.read_text(encoding="utf-8"))
        self.constraints: dict[str, Any] = cfg["squad_constraints"]
        self.profiles: dict[str, Any] = cfg["profiles"]

    @staticmethod
    def _player_objective_score(
        player: PlayerState, profile_cfg: dict[str, Any]
    ) -> float:
        """Computes a player's scalar utility score under the selected draft profile."""
        objective = profile_cfg["objective"]
        eo_anchor = float(profile_cfg.get("eo_anchor_strength", 0.0))
        eo = player.quant.top_10k_eo

        if objective == "floor_eo_anchored":
            return player.adjusted_xp_mean * (1.0 + eo_anchor * (eo - 0.5))

        if objective == "ceiling_90th":
            return player.adjusted_xp_ceiling * (1.0 + eo_anchor * eo)

        if objective == "horizon_5gw":
            return player.adjusted_xp_horizon * (1.0 + eo_anchor * (eo - 0.5))

        raise ValueError(f"Unknown solver objective: {objective}")

    def solve_profile(
        self,
        players: list[PlayerState],
        profile_name: ProfileKey,
        gameweek: int,
        budget_override: float | None = None,
    ) -> DraftSquad:
        """Solves for a 15-man squad, Starting XI, Bench, Captain, and Vice-Captain."""
        if profile_name not in self.profiles:
            raise ValueError(f"Unknown draft profile: {profile_name}")

        profile_cfg = self.profiles[profile_name]
        base_budget = float(self.constraints["budget"])
        total_budget = (
            float(budget_override) if budget_override is not None else base_budget
        )
        if budget_override is None and total_budget > 100.0:
            raise ValueError(
                f"Fresh squad drafts without an existing team cannot exceed £100.0m (got £{total_budget:.1f}m)."
            )
        bank_reserve = float(profile_cfg.get("min_bank_reserve", 0.0))
        spendable_budget = round(total_budget - bank_reserve, 2)

        bench_weight = float(profile_cfg.get("bench_weight", 0.12))
        max_per_club = int(self.constraints["max_per_club"])
        pos_quotas: dict[str, int] = self.constraints["positions"]

        eligible = [
            p
            for p in players
            if p.adjusted_xp_mean > 0.0 or p.adjusted_xp_horizon > 0.0
        ]
        # Prune pool to top 45 scorers + 15 cheapest active players per position
        kept_ids: set[int] = set()
        for pos_enum in Position:
            pos_group = [p for p in eligible if p.position == pos_enum]
            top_by_score = sorted(
                pos_group,
                key=lambda p: self._player_objective_score(p, profile_cfg),
                reverse=True,
            )[:45]
            cheapest = sorted(pos_group, key=lambda p: p.now_cost)[:15]
            kept_ids.update(p.player_id for p in top_by_score)
            kept_ids.update(p.player_id for p in cheapest)

        pool = [p for p in eligible if p.player_id in kept_ids]
        n = len(pool)
        if n < 15:
            raise ValueError(
                "Insufficient eligible players (fewer than 15) to build a squad."
            )

        scores = np.array(
            [self._player_objective_score(p, profile_cfg) for p in pool], dtype=float
        )
        costs = np.array([p.now_cost for p in pool], dtype=float)

        # Decision vector z of length 3*n:
        # [0 : n]     -> x_i (in 15-man squad)
        # [n : 2*n]   -> s_i (in Starting XI)
        # [2*n : 3*n] -> c_i (Captain, doubles starting score)
        c_obj = np.concatenate(
            [
                -bench_weight * scores,
                -(1.0 - bench_weight) * scores,
                -1.0 * scores,
            ]
        )

        rows: list[np.ndarray] = []
        lbs: list[float] = []
        ubs: list[float] = []

        def add_constraint(row: np.ndarray, lb: float, ub: float) -> None:
            rows.append(row)
            lbs.append(lb)
            ubs.append(ub)

        # 1. Logical nesting: s_i - x_i <= 0 and c_i - s_i <= 0
        for i in range(n):
            r_sx = np.zeros(3 * n)
            r_sx[i] = -1.0
            r_sx[n + i] = 1.0
            add_constraint(r_sx, -np.inf, 0.0)

            r_cs = np.zeros(3 * n)
            r_cs[n + i] = -1.0
            r_cs[2 * n + i] = 1.0
            add_constraint(r_cs, -np.inf, 0.0)

        # 2. Squad size = 15, Starting XI = 11, Captain = 1
        r_squad = np.zeros(3 * n)
        r_squad[:n] = 1.0
        add_constraint(
            r_squad,
            float(self.constraints["squad_size"]),
            float(self.constraints["squad_size"]),
        )

        r_start = np.zeros(3 * n)
        r_start[n : 2 * n] = 1.0
        add_constraint(r_start, 11.0, 11.0)

        r_cap = np.zeros(3 * n)
        r_cap[2 * n :] = 1.0
        add_constraint(r_cap, 1.0, 1.0)

        # 3. Budget constraint
        r_budget = np.zeros(3 * n)
        r_budget[:n] = costs
        add_constraint(r_budget, -np.inf, spendable_budget)

        # 4. Exact 15-man positional quotas (2 GKP, 5 DEF, 5 MID, 3 FWD)
        for pos_str, quota in pos_quotas.items():
            pos_enum = Position(pos_str)
            r_pos = np.zeros(3 * n)
            for i, p in enumerate(pool):
                if p.position == pos_enum:
                    r_pos[i] = 1.0
            add_constraint(r_pos, float(quota), float(quota))

        # 5. Valid Starting XI formation bounds (1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD)
        formation_bounds: dict[Position, tuple[float, float]] = {
            Position.GKP: (1.0, 1.0),
            Position.DEF: (3.0, 5.0),
            Position.MID: (2.0, 5.0),
            Position.FWD: (1.0, 3.0),
        }
        for pos_enum, (lb, ub) in formation_bounds.items():
            r_xi_pos = np.zeros(3 * n)
            for i, p in enumerate(pool):
                if p.position == pos_enum:
                    r_xi_pos[n + i] = 1.0
            add_constraint(r_xi_pos, lb, ub)

        # 6. Max 3 players per Premier League club
        for tid in {p.team_id for p in pool}:
            r_club = np.zeros(3 * n)
            for i, p in enumerate(pool):
                if p.team_id == tid:
                    r_club[i] = 1.0
            add_constraint(r_club, -np.inf, float(max_per_club))

        # 7. Profile-specific differential quotas
        if "max_differential_slots" in profile_cfg:
            r_max_diff = np.zeros(3 * n)
            for i, p in enumerate(pool):
                if p.quant.top_10k_eo < 0.10:
                    r_max_diff[n + i] = 1.0
            add_constraint(
                r_max_diff, -np.inf, float(profile_cfg["max_differential_slots"])
            )

        if "min_differential_slots" in profile_cfg:
            r_min_diff = np.zeros(3 * n)
            for i, p in enumerate(pool):
                if p.quant.top_10k_eo < 0.15:
                    r_min_diff[n + i] = 1.0
            add_constraint(
                r_min_diff, float(profile_cfg["min_differential_slots"]), np.inf
            )

        A = np.vstack(rows)
        constraints = LinearConstraint(A, lbs, ubs)
        bounds = Bounds(np.zeros(3 * n), np.ones(3 * n))
        integrality = np.ones(3 * n)

        result = milp(
            c=c_obj,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={"time_limit": 8.0, "mip_rel_gap": 0.005},
        )
        if result.x is None:
            raise RuntimeError(
                f"MILP solver failed to find optimal squad for {profile_name}: {result.message}"
            )

        sol = np.rint(result.x).astype(int)
        x_sol = sol[:n]
        s_sol = sol[n : 2 * n]
        c_sol = sol[2 * n :]

        selected_squad = [pool[i] for i in range(n) if x_sol[i] == 1]
        starting_xi = [pool[i] for i in range(n) if s_sol[i] == 1]
        bench = [pool[i] for i in range(n) if x_sol[i] == 1 and s_sol[i] == 0]

        bench.sort(
            key=lambda p: (0 if p.position == Position.GKP else 1, -p.adjusted_xp_mean)
        )

        cap_idx = int(np.argmax(c_sol))
        captain = pool[cap_idx]
        vice_candidates = [p for p in starting_xi if p.player_id != captain.player_id]
        vice_captain = max(
            vice_candidates,
            key=lambda p: self._player_objective_score(p, profile_cfg),
        )

        total_cost = round(sum(p.now_cost for p in selected_squad), 1)
        projected_xi_xp = round(
            sum(p.adjusted_xp_mean for p in starting_xi) + captain.adjusted_xp_mean,
            2,
        )

        return DraftSquad(
            profile_name=profile_name,
            display_title=profile_cfg["display_title"],
            gameweek=gameweek,
            total_cost=total_cost,
            max_budget=max(100.0, total_budget),
            starting_xi_ids=[p.player_id for p in starting_xi],
            bench_ids=[p.player_id for p in bench],
            captain_id=captain.player_id,
            vice_captain_id=vice_captain.player_id,
            projected_starting_xp=projected_xi_xp,
        )

    def solve_all_profiles(
        self,
        players: list[PlayerState],
        gameweek: int,
        budget_override: float | None = None,
    ) -> dict[ProfileKey, DraftSquad]:
        """Generates all three strategic draft options for the target gameweek."""
        profile_keys: list[ProfileKey] = [
            "shield_floor",
            "spear_ceiling",
            "horizon_value",
        ]
        return {
            key: self.solve_profile(
                players=players,
                profile_name=key,
                gameweek=gameweek,
                budget_override=budget_override,
            )
            for key in profile_keys
        }
