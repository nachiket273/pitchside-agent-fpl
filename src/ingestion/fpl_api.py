from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from schemas.player_state import (
    InjuryStatus,
    PlayerState,
    Position,
    QuantSignals,
)

ELEMENT_TYPE_TO_POS: dict[int, Position] = {
    1: Position.GKP,
    2: Position.DEF,
    3: Position.MID,
    4: Position.FWD,
}


class FPLIngestionClient:
    """Fetches and archives official FPL API data and extracts contextual signals."""

    def __init__(
        self,
        sources_path: Path = Path("config/sources.yaml"),
        raw_dir: Path = Path("data/raw"),
    ) -> None:
        self.sources = yaml.safe_load(sources_path.read_text())["fpl_api"]
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    async def fetch_and_archive(
        self, gameweek: int, strict_gw_check: bool = True
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Downloads live bootstrap-static & fixtures snapshots, tagged with UTC capture metadata."""
        async with httpx.AsyncClient(timeout=30.0) as client:
            boot_resp = await client.get(self.sources["bootstrap_url"])
            boot_resp.raise_for_status()
            bootstrap = boot_resp.json()

            fix_resp = await client.get(self.sources["fixtures_url"])
            fix_resp.raise_for_status()
            fixtures = fix_resp.json()

        next_events = [e["id"] for e in bootstrap.get("events", []) if e.get("is_next")]
        api_next_gw = next_events[0] if next_events else None

        if strict_gw_check and api_next_gw is not None and api_next_gw != gameweek:
            raise ValueError(
                f"Requested GW{gameweek}, but FPL API reports next deadline is GW{api_next_gw}. "
                f"Pass strict_gw_check=False to override."
            )

        bootstrap["_snapshot_meta"] = {
            "target_gw": gameweek,
            "api_next_gw": api_next_gw,
            "captured_at_utc": datetime.now(UTC).isoformat(),
        }

        (self.raw_dir / f"gw_{gameweek:02d}_bootstrap.json").write_text(
            json.dumps(bootstrap, indent=2)
        )
        (self.raw_dir / f"gw_{gameweek:02d}_fixtures.json").write_text(
            json.dumps(fixtures, indent=2)
        )
        return bootstrap, fixtures

    async def fetch_event_live(self, gameweek: int) -> dict[str, Any]:
        """Fetches exact per-gameweek stats (/api/event/{gw}/live/) for a completed GW."""
        url = self.sources["event_live_url"].format(gw=gameweek)
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            live_data = resp.json()

        (self.raw_dir / f"gw_{gameweek:02d}_live.json").write_text(
            json.dumps(live_data, indent=2)
        )
        return live_data

    def load_from_archive(
        self, gameweek: int
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Loads previously archived raw JSON snapshots for offline development or backtesting."""
        bootstrap = json.loads(
            (self.raw_dir / f"gw_{gameweek:02d}_bootstrap.json").read_text()
        )
        fixtures = json.loads(
            (self.raw_dir / f"gw_{gameweek:02d}_fixtures.json").read_text()
        )
        return bootstrap, fixtures

    def load_event_live_from_archive(self, gameweek: int) -> dict[str, Any]:
        """Loads archived per-gameweek live stats for Tuesday retrospective analysis."""
        return json.loads((self.raw_dir / f"gw_{gameweek:02d}_live.json").read_text())

    @staticmethod
    def _build_team_fixture_context(
        teams: list[dict[str, Any]],
        fixtures: list[dict[str, Any]],
        target_gw: int,
    ) -> dict[int, dict[str, Any]]:
        """Computes next-1 and next-5 fixture difficulty and congestion per team."""
        team_map: dict[int, dict[str, Any]] = {}
        for t in teams:
            team_map[t["id"]] = {
                "short_name": t["short_name"],
                "strength_att_home": t.get("strength_attack_home", 1100),
                "strength_att_away": t.get("strength_attack_away", 1100),
                "strength_def_home": t.get("strength_defence_home", 1100),
                "strength_def_away": t.get("strength_defence_away", 1100),
                "next_1_fdr": 3,
                "next_5_fdr": 3.0,
                "next_1_is_home": True,
                "next_1_opp_def": 1150,
                "next_1_opp_att": 1150,
                "is_dgw": False,
                "is_bgw": False,
            }

        raw_team_lookup = {t["id"]: t for t in teams}

        for team_id, ctx in team_map.items():
            upcoming = [
                f
                for f in fixtures
                if f.get("event") is not None
                and target_gw <= f["event"] < target_gw + 5
                and (f["team_h"] == team_id or f["team_a"] == team_id)
            ]
            upcoming.sort(key=lambda x: x["event"])

            gw1_matches = [f for f in upcoming if f["event"] == target_gw]
            if not gw1_matches:
                ctx["is_bgw"] = True
                ctx["next_1_fdr"] = 5
            else:
                if len(gw1_matches) > 1:
                    ctx["is_dgw"] = True
                first = gw1_matches[0]
                is_home = first["team_h"] == team_id
                opp_id = first["team_a"] if is_home else first["team_h"]
                opp = raw_team_lookup.get(opp_id, {})

                ctx["next_1_is_home"] = is_home
                ctx["next_1_fdr"] = (
                    first["team_h_difficulty"]
                    if is_home
                    else first["team_a_difficulty"]
                )
                ctx["next_1_opp_def"] = (
                    opp.get("strength_defence_away", 1150)
                    if is_home
                    else opp.get("strength_defence_home", 1150)
                )
                ctx["next_1_opp_att"] = (
                    opp.get("strength_attack_away", 1150)
                    if is_home
                    else opp.get("strength_attack_home", 1150)
                )

            if upcoming:
                fdrs = [
                    (
                        f["team_h_difficulty"]
                        if f["team_h"] == team_id
                        else f["team_a_difficulty"]
                    )
                    for f in upcoming
                ]
                ctx["next_5_fdr"] = round(sum(fdrs) / len(fdrs), 2)

        return team_map

    def build_player_states(
        self,
        bootstrap: dict[str, Any],
        fixtures: list[dict[str, Any]],
        target_gw: int,
        min_minutes_played: int = 90,
        allow_mismatched_snapshot: bool = False,
    ) -> list[PlayerState]:
        """Transforms raw FPL JSON payloads into validated PlayerState objects."""
        meta = bootstrap.get("_snapshot_meta")
        if (
            not allow_mismatched_snapshot
            and meta is not None
            and meta.get("target_gw") != target_gw
        ):
            raise ValueError(
                f"Snapshot was captured for GW{meta.get('target_gw')}, cannot build GW{target_gw} "
                f"without future data leakage. Pass allow_mismatched_snapshot=True to override."
            )

        team_ctx = self._build_team_fixture_context(
            bootstrap["teams"], fixtures, target_gw
        )
        players: list[PlayerState] = []

        for el in bootstrap["elements"]:
            total_mins = int(el.get("minutes", 0))
            if total_mins < min_minutes_played and el.get("status") != "a":
                continue

            team_id = int(el["team"])
            t_info = team_ctx[team_id]
            pos = ELEMENT_TYPE_TO_POS[int(el["element_type"])]

            ep_next = max(0.0, float(el.get("ep_next") or 0.0))
            xg_per_90 = float(el.get("expected_goals_per_90") or 0.0)
            xa_per_90 = float(el.get("expected_assists_per_90") or 0.0)
            ict = float(el.get("ict_index") or 0.0)
            form = float(el.get("form") or 0.0)
            selected_pct = float(el.get("selected_by_percent") or 0.0)

            pen_order = el.get("penalties_order")
            corner_order = el.get("corners_and_indirect_freekicks_order")
            fk_order = el.get("direct_freekicks_order")
            is_pen = pen_order == 1
            is_set_piece = (corner_order == 1) or (fk_order == 1)

            starts = max(1, int(el.get("starts") or 1))
            avg_mins_per_start = min(90, int(total_mins / starts))
            recent_14d_mins = avg_mins_per_start * 2 if form > 0 else 0

            eo_proxy = min(
                2.0, round((selected_pct / 100.0) * (1.15 if form >= 5.0 else 0.95), 3)
            )

            chance = el.get("chance_of_playing_next_round")
            chance_val = 100 if chance is None else int(chance)

            raw_status = el.get("status", "a")
            status = (
                InjuryStatus(raw_status)
                if raw_status in InjuryStatus._value2member_map_
                else InjuryStatus.UNAVAILABLE
            )

            quant = QuantSignals(
                fpl_ep_next=ep_next,
                xg_per_90=xg_per_90,
                xa_per_90=xa_per_90,
                ict_index=ict,
                form=form,
                top_10k_eo=eo_proxy,
                net_transfers_delta=int(el.get("transfers_in_event", 0))
                - int(el.get("transfers_out_event", 0)),
                is_penalty_taker=is_pen,
                is_primary_set_piece=is_set_piece,
                mins_last_14_days=recent_14d_mins,
                fixture_difficulty_next_1=t_info["next_1_fdr"],
                fixture_difficulty_next_5=t_info["next_5_fdr"],
            )

            player = PlayerState(
                player_id=int(el["id"]),
                web_name=el["web_name"],
                full_name=f"{el['first_name']} {el['second_name']}",
                team_id=team_id,
                team_short=t_info["short_name"],
                position=pos,
                now_cost=round(int(el["now_cost"]) / 10.0, 1),
                status=status,
                chance_of_playing=chance_val,
                selected_by_percent=selected_pct,
                quant=quant,
            )

            player._team_ctx = t_info  # type: ignore[attr-defined]
            players.append(player)

        return players
