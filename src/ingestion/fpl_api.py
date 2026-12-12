from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import yaml

from schemas.player_state import (
    InjuryStatus,
    PlayerState,
    Position,
    QualitativeModifier,
    QuantSignals,
)

FPL_BASE_URL = "https://fantasy.premierleague.com/api"

_ELEMENT_TYPE_TO_POS: dict[int, Position] = {
    1: Position.GKP,
    2: Position.DEF,
    3: Position.MID,
    4: Position.FWD,
}

_STATUS_MAP: dict[str, InjuryStatus] = {
    "a": InjuryStatus.AVAILABLE,
    "d": InjuryStatus.DOUBTFUL,
    "i": InjuryStatus.INJURED,
    "s": InjuryStatus.SUSPENDED,
    "u": InjuryStatus.UNAVAILABLE,
}


class FPLIngestionClient:
    """Fetches, caches, and normalizes official Fantasy Premier League API payloads."""

    def __init__(
        self,
        raw_dir: Path = Path("data/raw"),
        timeout_seconds: float = 20.0,
    ) -> None:
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds
        self._headers = {
            "User-Agent": "Mozilla/5.0 (compatible; PitchsideAgentFPL/1.0)",
            "Accept": "application/json",
        }

    def load_from_archive(
        self, gameweek: int
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Synchronously loads archived bootstrap-static and fixtures JSON for a gameweek."""
        boot_path = self.raw_dir / f"gw_{gameweek}_bootstrap.json"
        fix_path = self.raw_dir / f"gw_{gameweek}_fixtures.json"
        if not boot_path.exists():
            raise FileNotFoundError(f"Missing archived bootstrap file: {boot_path}")
        if not fix_path.exists():
            raise FileNotFoundError(f"Missing archived fixtures file: {fix_path}")
        bootstrap = json.loads(boot_path.read_text(encoding="utf-8"))
        fixtures = json.loads(fix_path.read_text(encoding="utf-8"))
        return bootstrap, fixtures

    async def fetch_and_archive(
        self, gameweek: int
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Fetches live bootstrap-static and fixtures from FPL and writes them to data/raw."""
        bootstrap = await self.fetch_bootstrap(gameweek=gameweek, offline=False)
        fixtures = await self.fetch_fixtures(gameweek=gameweek, offline=False)
        return bootstrap, fixtures

    async def _get_json(self, path: str) -> Any:
        url = f"{FPL_BASE_URL}/{path.lstrip('/')}"
        async with httpx.AsyncClient(
            headers=self._headers,
            timeout=self.timeout_seconds,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()

    async def fetch_bootstrap(
        self, gameweek: int, offline: bool = False
    ) -> dict[str, Any]:
        """Loads bootstrap-static from disk when offline or fetches & archives it."""
        cache_path = self.raw_dir / f"gw_{gameweek}_bootstrap.json"
        if offline:
            if not cache_path.exists():
                raise FileNotFoundError(
                    f"Offline mode enabled but missing cached bootstrap file: {cache_path}"
                )
            return json.loads(cache_path.read_text(encoding="utf-8"))

        data = await self._get_json("bootstrap-static/")
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    async def fetch_fixtures(
        self, gameweek: int, offline: bool = False
    ) -> list[dict[str, Any]]:
        """Loads fixtures from disk when offline or fetches & archives them."""
        cache_path = self.raw_dir / f"gw_{gameweek}_fixtures.json"
        if offline:
            if not cache_path.exists():
                raise FileNotFoundError(
                    f"Offline mode enabled but missing cached fixtures file: {cache_path}"
                )
            return json.loads(cache_path.read_text(encoding="utf-8"))

        data = await self._get_json("fixtures/")
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def load_event_live_from_archive(self, gameweek: int) -> dict[str, Any]:
        """Synchronously loads archived gw_<gw>_live.json for post-GW retrospective scoring."""
        live_path = self.raw_dir / f"gw_{gameweek}_live.json"
        if not live_path.exists():
            raise FileNotFoundError(f"Missing archived live event file: {live_path}")
        return json.loads(live_path.read_text(encoding="utf-8"))

    async def fetch_event_live(self, gameweek: int) -> dict[str, Any]:
        """Fetches live event points for a completed gameweek and archives it."""
        data = await self._get_json(f"event/{gameweek}/live/")
        live_path = self.raw_dir / f"gw_{gameweek}_live.json"
        live_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def build_player_states(
        self,
        bootstrap: dict[str, Any],
        fixtures: list[dict[str, Any]],
        target_gw: int | None = None,
        *,
        gameweek: int | None = None,
    ) -> list[PlayerState]:
        """Normalizes raw FPL bootstrap + fixtures into typed PlayerState models."""
        resolved_gw = target_gw if target_gw is not None else gameweek
        if resolved_gw is None:
            raise ValueError("Either target_gw or gameweek must be provided.")

        snap_meta = bootstrap.get("_snapshot_meta")

        if isinstance(snap_meta, dict):
            snap_gw = snap_meta.get("target_gw")
            if snap_gw is not None and int(snap_gw) != int(resolved_gw):
                raise ValueError(
                    f"Snapshot was captured for GW{snap_gw}, cannot build player states for GW{resolved_gw}."
                )

        teams_raw: list[dict[str, Any]] = bootstrap.get("teams", [])
        team_short_map: dict[int, str] = {
            int(t["id"]): str(t.get("short_name", "UNK")) for t in teams_raw
        }

        # Rank clubs 1..20 by live table standing (points, goal_difference, goals_for)
        teams_ranked = sorted(
            teams_raw,
            key=lambda t: (
                int(t.get("points", 0)),
                int(t.get("goal_difference", 0)),
                int(t.get("goals_for", 0)),
            ),
            reverse=True,
        )
        team_pos_map: dict[int, int] = {}
        for idx, t in enumerate(teams_ranked):
            tid = int(t["id"])
            explicit_pos = int(t.get("position") or 0)
            team_pos_map[tid] = explicit_pos if 1 <= explicit_pos <= 20 else (idx + 1)

        team_form_map: dict[int, float] = {}
        for t in teams_raw:
            tid = int(t["id"])
            raw_form = t.get("form")
            team_form_map[tid] = (
                max(0.0, float(raw_form)) if raw_form not in (None, "") else 1.2
            )

        # Compute next-1 GW and next-5 GW Fixture Difficulty Rating (FDR) per team
        team_fdr_list: dict[int, list[int]] = {int(t["id"]): [] for t in teams_raw}
        for fx in sorted(fixtures, key=lambda f: int(f.get("event") or 999)):
            ev = fx.get("event")
            if ev is None:
                continue
            ev_int = int(ev)
            if resolved_gw <= ev_int < resolved_gw + 5:
                h_id = int(fx["team_h"])
                a_id = int(fx["team_a"])
                if h_id in team_fdr_list:
                    team_fdr_list[h_id].append(int(fx.get("team_h_difficulty") or 3))
                if a_id in team_fdr_list:
                    team_fdr_list[a_id].append(int(fx.get("team_a_difficulty") or 3))

        team_fdr_1: dict[int, float] = {}
        team_fdr_5: dict[int, float] = {}
        for tid, diffs in team_fdr_list.items():
            # 0 fixtures in target gameweek = Blank Gameweek (assign difficulty 5.0)
            team_fdr_1[tid] = max(1.0, min(5.0, float(diffs[0]) if diffs else 5.0))
            team_fdr_5[tid] = max(
                1.0, min(5.0, round(sum(diffs) / len(diffs), 2) if diffs else 3.0)
            )

        players: list[PlayerState] = []
        for el in bootstrap.get("elements", []):
            pos = _ELEMENT_TYPE_TO_POS.get(int(el.get("element_type", 0)))
            if pos is None:
                continue

            pid = int(el["id"])
            team_id = int(el["team"])
            raw_status = str(el.get("status", "a"))
            status = _STATUS_MAP.get(raw_status, InjuryStatus.AVAILABLE)

            raw_chance = el.get("chance_of_playing_next_round")
            if raw_chance is not None:
                chance = max(0, min(100, int(raw_chance)))
            elif status in {
                InjuryStatus.INJURED,
                InjuryStatus.SUSPENDED,
                InjuryStatus.UNAVAILABLE,
            }:
                chance = 0
            else:
                chance = 100

            news_text = str(el.get("news") or "").strip()
            qual = QualitativeModifier(
                minutes_risk_multiplier=1.0,
                morale_tactical_multiplier=1.0,
                confidence=0.6 if news_text else 0.5,
                risk_tags=[],
                evidence_summary=news_text,
            )

            selected_pct = max(
                0.0, min(100.0, float(el.get("selected_by_percent") or 0.0))
            )
            quant = QuantSignals(
                fpl_ep_next=max(0.0, float(el.get("ep_next") or 0.0)),
                xg_per_90=max(0.0, float(el.get("expected_goals_per_90") or 0.0)),
                xa_per_90=max(0.0, float(el.get("expected_assists_per_90") or 0.0)),
                ict_index=max(0.0, float(el.get("ict_index") or 0.0)),
                form=max(0.0, float(el.get("form") or 0.0)),
                implied_goal_prob=0.0,
                implied_assist_prob=0.0,
                implied_cs_prob=0.0,
                top_10k_eo=max(0.0, min(1.0, round(selected_pct / 100.0, 4))),
                net_transfers_delta=int(el.get("transfers_in_event", 0))
                - int(el.get("transfers_out_event", 0)),
                is_penalty_taker=(el.get("penalties_order") == 1),
                is_primary_set_piece=(
                    el.get("corners_and_indirect_freekicks_order") == 1
                    or el.get("direct_freekicks_order") == 1
                ),
                mins_last_14_days=0,
                midweek_european_travel=False,
                fixture_difficulty_next_1=team_fdr_1.get(team_id, 3.0),
                fixture_difficulty_next_5=team_fdr_5.get(team_id, 3.0),
                team_league_pos=max(1, min(20, team_pos_map.get(team_id, 10))),
                team_recent_form=max(0.0, team_form_map.get(team_id, 1.2)),
            )

            full_name = (
                f"{el.get('first_name', '')} {el.get('second_name', '')}".strip()
            )
            players.append(
                PlayerState(
                    player_id=pid,
                    web_name=str(el.get("web_name", f"Player_{pid}")),
                    full_name=full_name or str(el.get("web_name", f"Player_{pid}")),
                    team_id=team_id,
                    team_short=team_short_map.get(team_id, "UNK"),
                    position=pos,
                    now_cost=max(3.5, round(int(el.get("now_cost", 45)) / 10.0, 1)),
                    status=status,
                    chance_of_playing=chance,
                    selected_by_percent=selected_pct,
                    quant=quant,
                    qual=qual,
                )
            )

        return players

    @staticmethod
    def _estimate_free_transfers(history_data: dict[str, Any], target_gw: int) -> int:
        """Simulates rolling Free Transfers (1..5) from completed gameweek history."""
        chip_by_gw = {
            int(c["event"]): str(c.get("name", ""))
            for c in history_data.get("chips", [])
        }
        ft = 1
        for gw_row in sorted(
            history_data.get("current", []), key=lambda r: int(r.get("event", 0))
        ):
            ev = int(gw_row.get("event", 0))
            if ev >= target_gw:
                break
            chip = chip_by_gw.get(ev, "")
            if chip in {"wildcard", "freehit"}:
                continue
            transfers_made = int(gw_row.get("event_transfers", 0))
            remaining = max(0, ft - transfers_made)
            ft = min(5, remaining + 1)
        return ft

    async def sync_manager_team(
        self,
        manager_id: int,
        target_gw: int,
        output_path: Path = Path("config/my_team.yaml"),
        free_transfers_override: int | None = None,
    ) -> dict[str, Any]:
        """Pulls public FPL squad picks, bank, chips, and FTs into config/my_team.yaml."""
        existing_cfg: dict[str, Any] = {}
        if output_path.exists():
            loaded = yaml.safe_load(output_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_cfg = loaded

        existing_selling_prices: dict[int, float] = {
            int(item["player_id"]): float(item["selling_price"])
            for item in existing_cfg.get("squad", [])
            if "player_id" in item and "selling_price" in item
        }

        bootstrap = await self.fetch_bootstrap(gameweek=target_gw, offline=False)
        name_lookup: dict[int, str] = {
            int(el["id"]): str(el["web_name"]) for el in bootstrap.get("elements", [])
        }
        price_lookup: dict[int, float] = {
            int(el["id"]): round(int(el.get("now_cost", 45)) / 10.0, 1)
            for el in bootstrap.get("elements", [])
        }

        # Fetch picks from the most recently completed gameweek (target_gw - 1)
        picks_gw = max(1, target_gw - 1)
        picks_data = await self._get_json(f"entry/{manager_id}/event/{picks_gw}/picks/")
        history_data = await self._get_json(f"entry/{manager_id}/history/")

        squad_entries: list[dict[str, Any]] = []
        for pick in picks_data.get("picks", []):
            pid = int(pick["element"])

            live_cp = price_lookup.get(pid, 4.5)
            saved_sp = existing_selling_prices.get(pid)
            sell_price = min(saved_sp, live_cp) if saved_sp is not None else live_cp

            # sell_price = existing_selling_prices.get(pid, price_lookup.get(pid, 4.5))
            squad_entries.append(
                {
                    "player_id": pid,
                    "web_name": name_lookup.get(pid, f"ID_{pid}"),
                    "selling_price": sell_price,
                }
            )

        raw_bank = int(picks_data.get("entry_history", {}).get("bank", 0))
        bank_millions = round(raw_bank / 10.0, 1)

        # Determine chip availability in the current half-season (GW1-19 vs GW20-38)
        half_start = 1 if target_gw <= 19 else 20
        used_chips = {
            str(c.get("name", ""))
            for c in history_data.get("chips", [])
            if half_start <= int(c.get("event", 0)) < target_gw
        }
        chips_available = {
            "wildcard": "wildcard" not in used_chips,
            "free_hit": "freehit" not in used_chips,
            "bench_boost": "bboost" not in used_chips,
            "triple_captain": "3xc" not in used_chips,
        }

        if free_transfers_override is not None:
            resolved_ft = free_transfers_override
        elif history_data.get("current"):
            resolved_ft = self._estimate_free_transfers(history_data, target_gw)
        else:
            resolved_ft = int(existing_cfg.get("free_transfers", 1))

        synced_payload: dict[str, Any] = {
            "manager_id": manager_id,
            "gameweek": target_gw,
            "bank": bank_millions,
            "free_transfers": resolved_ft,
            "max_hits_allowed": int(existing_cfg.get("max_hits_allowed", 1)),
            "chips_available": chips_available,
            "chip_thresholds": existing_cfg.get(
                "chip_thresholds",
                {
                    "triple_captain_min_gain": 8.5,
                    "bench_boost_min_gain": 18.5,
                    "free_hit_min_gain": 14.0,
                    "wildcard_min_5gw_gain": 38.0,
                },
            ),
            "squad": squad_entries,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            yaml.safe_dump(synced_payload, sort_keys=False),
            encoding="utf-8",
        )
        return synced_payload
