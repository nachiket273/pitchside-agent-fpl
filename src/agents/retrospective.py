from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from schemas.player_state import (
    DraftSquad,
    ErrorCategory,
    PlayerRetrospective,
    PlayerState,
    RetrospectiveReport,
)


class RetrospectiveEvaluator:
    """Evaluates post-GW squad accuracy, attributes errors, and applies bounded weight updates."""

    def __init__(self, weights_path: Path = Path("config/weights.yaml")) -> None:
        self.weights_path = weights_path

    @staticmethod
    def _parse_live_stats(live_event_data: dict[str, Any]) -> dict[int, dict[str, Any]]:
        """Extracts actual minutes, points, xG, and xA keyed by player_id."""
        parsed: dict[int, dict[str, Any]] = {}
        for el in live_event_data.get("elements", []):
            pid = int(el["id"])
            stats = el.get("stats", {})
            parsed[pid] = {
                "minutes": int(stats.get("minutes", 0)),
                "total_points": int(stats.get("total_points", 0)),
                "xg": float(stats.get("expected_goals") or 0.0),
                "xa": float(stats.get("expected_assists") or 0.0),
            }
        return parsed

    @staticmethod
    def _classify_player_error(
        player: PlayerState, actual: dict[str, Any]
    ) -> tuple[ErrorCategory, str]:
        """Separates single-week finishing noise from actionable minutes or tactical misses."""
        pred = player.adjusted_xp_mean
        pts = actual["total_points"]
        mins = actual["minutes"]
        xg_xa = actual["xg"] + actual["xa"]
        delta = pts - pred

        if abs(delta) < 3.0:
            return ErrorCategory.ACCURATE, "Within normal single-gameweek expectation."

        # 1. Unexpected benching or early substitution despite strong minutes projection
        if pred >= 4.0 and mins < 30 and player.qual.minutes_risk_multiplier >= 0.85:
            return (
                ErrorCategory.MINUTES_ROTATION,
                f"Predicted {pred:.1f} xP with {player.qual.minutes_risk_multiplier:.2f} min mult, but played only {mins} mins.",
            )

        # 2. High underlying xG+xA with low actual return -> statistical finishing variance (noise)
        if delta <= -3.0 and mins >= 60 and xg_xa >= 0.45:
            return (
                ErrorCategory.FINISHING_VARIANCE,
                f"Good process ({xg_xa:.2f} xG+xA in {mins} mins) despite {pts} pts; masked as noise.",
            )

        # 3. Played full match with poor underlying numbers despite high projection -> tactical/morale miss
        if delta <= -3.5 and mins >= 60 and xg_xa < 0.25:
            return (
                ErrorCategory.TACTICAL_MORALE,
                f"Underperformed projection ({pred:.1f} -> {pts} pts) with low underlying threat ({xg_xa:.2f} xG+xA).",
            )

        return ErrorCategory.ACCURATE, "Standard match outcome variance."

    def _compute_and_apply_weight_updates(
        self,
        gameweek: int,
        misses: list[PlayerRetrospective],
        apply_updates: bool = True,
    ) -> dict[str, float]:
        """Applies bounded ±learning_rate EMA adjustments and re-normalizes xp_weights."""
        cfg = yaml.safe_load(self.weights_path.read_text(encoding="utf-8"))
        meta = cfg["meta"]
        xp_weights: dict[str, float] = cfg["xp_weights"]
        risk_params: dict[str, float] = cfg["risk_parameters"]

        lr = float(meta.get("learning_rate", 0.02))
        min_b = float(meta.get("min_weight_bound", 0.05))
        max_b = float(meta.get("max_weight_bound", 0.60))

        rotation_misses = sum(
            1 for m in misses if m.category == ErrorCategory.MINUTES_ROTATION
        )
        tactical_misses = sum(
            1 for m in misses if m.category == ErrorCategory.TACTICAL_MORALE
        )

        deltas: dict[str, float] = {}

        # Tune fatigue decay & FPL availability signal if unexpected benchings occurred
        if rotation_misses >= 2:
            old_decay = float(risk_params["fatigue_decay_factor"])
            new_decay = round(max(0.75, old_decay * (1.0 - lr)), 4)
            if new_decay != old_decay:
                risk_params["fatigue_decay_factor"] = new_decay
                deltas["risk_parameters.fatigue_decay_factor"] = round(
                    new_decay - old_decay, 4
                )

            old_fpl = float(xp_weights["w_fpl_ep"])
            xp_weights["w_fpl_ep"] = min(max_b, old_fpl * (1.0 + lr))

        # Shift weight slightly toward rolling xG/xA if static market/fixture priors missed tactical drops
        if tactical_misses >= 2:
            old_xg = float(xp_weights["w_rolling_xg_xa"])
            old_fix = float(xp_weights["w_fixture_difficulty"])
            xp_weights["w_rolling_xg_xa"] = min(max_b, old_xg * (1.0 + lr))
            xp_weights["w_fixture_difficulty"] = max(min_b, old_fix * (1.0 - lr))

        # Re-normalize xp_weights so they sum strictly to 1.0
        if rotation_misses >= 2 or tactical_misses >= 2:
            before_norm = yaml.safe_load(self.weights_path.read_text(encoding="utf-8"))[
                "xp_weights"
            ]
            total_w = sum(xp_weights.values())
            for k, val in xp_weights.items():
                xp_weights[k] = round(val / total_w, 6)
            # Absorb any 1e-6 rounding residual on the largest weight
            residual = round(1.0 - sum(xp_weights.values()), 6)
            largest_key = max(xp_weights, key=lambda k: xp_weights[k])
            xp_weights[largest_key] = round(xp_weights[largest_key] + residual, 6)

            for k, new_val in xp_weights.items():
                diff = round(new_val - float(before_norm[k]), 6)
                if abs(diff) > 0:
                    deltas[f"xp_weights.{k}"] = diff

        if apply_updates and deltas:
            meta["last_updated_gw"] = gameweek
            self.weights_path.write_text(
                yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
            )

        return deltas

    def evaluate_gameweek(
        self,
        gameweek: int,
        players: list[PlayerState],
        drafts: dict[str, DraftSquad],
        live_event_data: dict[str, Any],
        apply_updates: bool = True,
    ) -> RetrospectiveReport:
        """Scores all drafted squads against actual GW points and updates feature weights."""
        player_map = {p.player_id: p for p in players}
        live_map = self._parse_live_stats(live_event_data)

        squad_results: dict[str, dict[str, float]] = {}
        evaluated_ids: set[int] = set()

        for profile_key, squad in drafts.items():
            actual_xi_pts = 0
            for pid in squad.starting_xi_ids:
                evaluated_ids.add(pid)
                pts = live_map.get(pid, {}).get("total_points", 0)
                actual_xi_pts += pts * (2 if pid == squad.captain_id else 1)

            bench_pts = sum(
                live_map.get(pid, {}).get("total_points", 0) for pid in squad.bench_ids
            )

            squad_results[profile_key] = {
                "predicted": round(squad.projected_starting_xp, 2),
                "actual": float(actual_xi_pts),
                "bench_points": float(bench_pts),
                "delta": round(float(actual_xi_pts) - squad.projected_starting_xp, 2),
            }

        notable_misses: list[PlayerRetrospective] = []
        for pid in sorted(evaluated_ids):
            player = player_map.get(pid)
            actual = live_map.get(pid)
            if player is None or actual is None:
                continue

            category, note = self._classify_player_error(player, actual)
            if category != ErrorCategory.ACCURATE:
                notable_misses.append(
                    PlayerRetrospective(
                        player_id=pid,
                        web_name=player.web_name,
                        predicted_xp=player.adjusted_xp_mean,
                        actual_points=actual["total_points"],
                        actual_minutes=actual["minutes"],
                        actual_xg_plus_xa=round(actual["xg"] + actual["xa"], 3),
                        error_delta=round(
                            float(actual["total_points"]) - player.adjusted_xp_mean, 2
                        ),
                        category=category,
                        attribution_note=note,
                    )
                )

        applied_deltas = self._compute_and_apply_weight_updates(
            gameweek=gameweek,
            misses=notable_misses,
            apply_updates=apply_updates,
        )

        hypotheses: list[str] = []
        finishing_noise_count = sum(
            1 for m in notable_misses if m.category == ErrorCategory.FINISHING_VARIANCE
        )
        if finishing_noise_count >= 2:
            hypotheses.append(
                f"GW{gameweek}: {finishing_noise_count} starters suffered high-xG finishing variance; "
                "monitor goalkeeper save-percentage overperformance feature in shadow backtest."
            )

        return RetrospectiveReport(
            gameweek=gameweek,
            squad_results=squad_results,
            notable_misses=notable_misses,
            applied_weight_deltas=applied_deltas,
            sandbox_hypotheses=hypotheses,
        )
