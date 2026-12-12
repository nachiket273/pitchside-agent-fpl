from __future__ import annotations

import asyncio
from pathlib import Path

import yaml
from openai import AsyncOpenAI, OpenAIError

from schemas.player_state import DraftSquad, PlayerState, Position
from src.optimizer.milp_solver import ProfileKey

NARRATOR_SYSTEM_PROMPT = """You are the Chief Fantasy Premier League (FPL) Analyst writing a crisp, insightful weekly scouting briefing.
You will be given a solver-verified 15-man FPL draft squad along with each player's quantitative signals (price, adjusted xP, implied goal/clean-sheet probabilities, Top 10k Effective Ownership, 5-GW FDR) and qualitative news modifiers (morale/minutes multipliers, risk tags, press conference evidence).

Rules:
1. Ground EVERY claim strictly in the provided player metrics and news evidence. Never invent injuries, fixtures, or stats.
2. Structure the response in clean Markdown with three concise sections:
   - **Strategic Identity & Core Spine:** Why this squad fits its profile (Floor protection, Ceiling hunting, or 5-GW Horizon value).
   - **Captaincy & Key Picks:** Justify the Captain, Vice-Captain, and 2-3 standout picks using their exact xP, odds, or morale/tactical tags.
   - **Watchlist & Risks:** Flag any rotation, fatigue, or injury doubts in the squad.
3. Keep it sharp, actionable, and under 300 words.

CRITICAL: Mention ONLY the exact player web_names, teams, prices, and numbers listed in the Roster block below. NEVER invent or substitute other footballers (such as Mahrez or Weghorst) or alter a player's club."""


_HALLUCINATION_BLOCKLIST: tuple[str, ...] = (
    "mahrez",
    "weghorst",
    "adebayor",
    "aguero",
    "hazard",
    "kane",
    "ronaldo",
)


class ChiefAnalystNarrator:
    """Generates Markdown scouting reports explaining the three MILP-optimized FPL drafts."""

    def __init__(
        self,
        sources_path: Path = Path("config/sources.yaml"),
        client: AsyncOpenAI | None = None,
    ) -> None:
        llm_cfg = yaml.safe_load(sources_path.read_text(encoding="utf-8"))["llm"]
        self.model: str = llm_cfg["model"]
        self.temperature: float = min(
            0.25, float(llm_cfg.get("temperature", 0.1)) + 0.05
        )
        self.client = client or AsyncOpenAI(
            base_url=llm_cfg["base_url"],
            api_key=llm_cfg.get("api_key", "ollama"),
            timeout=float(llm_cfg.get("timeout_seconds", 35)),
        )

    @staticmethod
    def _format_squad_dossier(
        squad: DraftSquad, player_map: dict[int, PlayerState]
    ) -> str:
        """Builds a compact, structured data dossier for the LLM prompt."""
        cap = player_map[squad.captain_id]
        vc = player_map[squad.vice_captain_id]

        lines = [
            f"Profile: {squad.display_title} ({squad.profile_name})",
            f"Gameweek: {squad.gameweek} | Total Cost: £{squad.total_cost:.1f}m | Projected XI xP (incl. Cap): {squad.projected_starting_xp:.2f}",
            f"Captain: {cap.web_name} [{cap.full_name}] ({cap.team_short}) | Vice-Captain: {vc.web_name} [{vc.full_name}] ({vc.team_short})",
            "\nStarting XI:",
        ]

        for pid in squad.starting_xi_ids:
            p = player_map[pid]
            tag_str = f" tags={p.qual.risk_tags}" if p.qual.risk_tags else ""
            note_str = (
                f" | Note: {p.qual.evidence_summary}"
                if p.qual.evidence_summary
                and p.qual.evidence_summary != "No major team news reported."
                else ""
            )
            lines.append(
                f"- [{p.position.value}] {p.web_name} [{p.full_name}] ({p.team_short}, £{p.now_cost:.1f}m): "
                f"NextGW_xP={p.adjusted_xp_mean:.2f}, Ceiling_xP={p.adjusted_xp_ceiling:.2f}, "
                f"FiveGW_Total_xP={p.adjusted_xp_horizon:.1f}, Top10k_EO={p.quant.top_10k_eo * 100:.0f}%, "
                f"GoalProb={p.quant.implied_goal_prob * 100:.0f}%, CSProb={p.quant.implied_cs_prob * 100:.0f}%, "
                f"MinMult={p.qual.minutes_risk_multiplier:.2f}, MoraleMult={p.qual.morale_tactical_multiplier:.2f}"
                f"{tag_str}{note_str}"
            )

        lines.append("\nBench:")
        for pid in squad.bench_ids:
            p = player_map[pid]
            lines.append(
                f"- [{p.position.value}] {p.web_name} [{p.full_name}] ({p.team_short}, £{p.now_cost:.1f}m): "
                f"NextGW_xP={p.adjusted_xp_mean:.2f}"
            )

        return "\n".join(lines)

    @staticmethod
    def _contains_hallucination(
        text: str, squad: DraftSquad, player_map: dict[int, PlayerState]
    ) -> bool:
        """Detects retired/unlisted player names if the 7B model drifts off-roster."""
        roster_text = " ".join(
            f"{player_map[pid].web_name} {player_map[pid].full_name}".lower()
            for pid in (squad.starting_xi_ids + squad.bench_ids)
        )
        lowered = text.lower()
        return any(
            bad_name in lowered and bad_name not in roster_text
            for bad_name in _HALLUCINATION_BLOCKLIST
        )

    @staticmethod
    def _fallback_report(squad: DraftSquad, player_map: dict[int, PlayerState]) -> str:
        """Deterministic Markdown report used when the local LLM server is unavailable or drifts."""
        cap = player_map[squad.captain_id]
        vc = player_map[squad.vice_captain_id]
        starters = [player_map[pid] for pid in squad.starting_xi_ids]
        top_picks = sorted(starters, key=lambda p: p.adjusted_xp_mean, reverse=True)[:3]
        flagged = [
            p
            for p in starters
            if p.qual.minutes_risk_multiplier < 0.95 or p.qual.risk_tags
        ]

        picks_md = "\n".join(
            f"- **{p.web_name} ({p.team_short}, £{p.now_cost:.1f}m):** "
            f"Projected {p.adjusted_xp_mean:.2f} xP (Ceiling {p.adjusted_xp_ceiling:.2f}, "
            f"5-GW xP {p.adjusted_xp_horizon:.1f}, Top 10k EO {p.quant.top_10k_eo * 100:.0f}%)."
            for p in top_picks
        )
        risk_md = (
            "\n".join(
                f"- **{p.web_name} ({p.team_short}):** Minutes multiplier {p.qual.minutes_risk_multiplier:.2f} — {p.qual.evidence_summary}"
                for p in flagged
            )
            if flagged
            else "- No major injury or rotation flags detected across the Starting XI."
        )

        return (
            f"### {squad.display_title}\n"
            f"**Cost:** £{squad.total_cost:.1f}m | **Projected Starting XI xP:** {squad.projected_starting_xp:.2f} pts\n\n"
            f"**Captaincy:** **{cap.web_name}** ({cap.adjusted_xp_mean:.2f} xP) takes the armband, "
            f"backed up by Vice-Captain **{vc.web_name}** ({vc.adjusted_xp_mean:.2f} xP).\n\n"
            f"**Core Drivers:**\n{picks_md}\n\n"
            f"**Watchlist & Risks:**\n{risk_md}"
        )

    @staticmethod
    def _format_player_line(
        p: PlayerState, is_cap: bool = False, is_vc: bool = False
    ) -> str:
        role_tag = " (C)" if is_cap else (" (VC)" if is_vc else "")
        cs_note = (
            f", CleanSheetProb={p.quant.implied_cs_prob:.0%}"
            if p.position in {Position.GKP, Position.DEF}
            else ""
        )
        news_note = (
            f" | News: {p.qual.evidence_summary}" if p.qual.evidence_summary else ""
        )
        return (
            f"- {p.web_name} [{p.full_name}]{role_tag} ({p.position.value}, {p.team_short}, £{p.now_cost:.1f}m): "
            f"NextGW_xP={p.adjusted_xp_mean:.2f}, Ceiling_xP={p.adjusted_xp_ceiling:.2f}, "
            f"FiveGW_Total_xP={p.adjusted_xp_horizon:.1f}, AvgFixtureDifficulty={p.quant.fixture_difficulty_next_5:.1f}/5, "
            f"Ownership={p.quant.top_10k_eo:.0%}{cs_note}{news_note}"
        )

    async def narrate_squad(
        self, squad: DraftSquad, player_map: dict[int, PlayerState]
    ) -> DraftSquad:
        """Populates squad.narrative_report using the local LLM (with deterministic fallback)."""
        dossier = self._format_squad_dossier(squad, player_map)
        try:
            response = await asyncio.wait_for(
                self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_tokens=650,
                    messages=[
                        {"role": "system", "content": NARRATOR_SYSTEM_PROMPT},
                        {"role": "user", "content": dossier},
                    ],
                    extra_body={
                        "keep_alive": "10m",
                        "options": {
                            "num_ctx": 2048,
                            "num_predict": 650,
                        },
                    },
                ),
                timeout=25.0,
            )
            content = response.choices[0].message.content
            if (
                content
                and content.strip()
                and not self._contains_hallucination(content, squad, player_map)
            ):
                squad.narrative_report = content.strip()
                return squad
        except (OpenAIError, OSError, ValueError, TimeoutError):
            pass

        squad.narrative_report = self._fallback_report(squad, player_map)
        return squad

    async def generate_weekly_briefing(
        self,
        drafts: dict[ProfileKey, DraftSquad],
        players: list[PlayerState],
        output_dir: Path = Path("data/processed"),
        report_filename: str | None = None,
    ) -> str:
        """Narrates all three draft options and compiles a comparative Markdown scouting briefing."""
        player_map = {p.player_id: p for p in players}
        ordered_keys: list[ProfileKey] = [
            "shield_floor",
            "spear_ceiling",
            "horizon_value",
        ]

        for key in ordered_keys:
            if key in drafts:
                await self.narrate_squad(drafts[key], player_map)

        gw = next(iter(drafts.values())).gameweek
        shield_xi = set(drafts["shield_floor"].starting_xi_ids)
        spear_xi = set(drafts["spear_ceiling"].starting_xi_ids)
        horizon_xi = set(drafts["horizon_value"].starting_xi_ids)
        consensus_ids = shield_xi & spear_xi & horizon_xi
        consensus_names = [player_map[pid].web_name for pid in sorted(consensus_ids)]

        header_lines = [
            f"# ⚽ Gameweek {gw} — Pitchside Multi-Agent Scouting Report",
            "",
            "## Portfolio Comparison Matrix",
            "",
            "| Draft Option | Cost | Projected XI xP | Captain | Vice-Captain |",
            "| :--- | :---: | :---: | :--- | :--- |",
        ]

        for key in ordered_keys:
            sq = drafts[key]
            cap_name = player_map[sq.captain_id].web_name
            vc_name = player_map[sq.vice_captain_id].web_name
            header_lines.append(
                f"| **{sq.display_title}** | £{sq.total_cost:.1f}m | {sq.projected_starting_xp:.2f} | {cap_name} | {vc_name} |"
            )

        consensus_str = (
            ", ".join(f"**{name}**" for name in consensus_names)
            if consensus_names
            else "None (fully divergent strategies this week)"
        )
        header_lines.extend(
            [
                "",
                f"**Universal Consensus Picks (Selected in all 3 XI drafts):** {consensus_str}",
                "",
                "---",
                "",
            ]
        )

        sections = []
        for key in ordered_keys:
            sq = drafts[key]
            xi_names = ", ".join(
                f"{player_map[pid].web_name}{' (C)' if pid == sq.captain_id else (' (VC)' if pid == sq.vice_captain_id else '')}"
                for pid in sq.starting_xi_ids
            )
            bench_names = ", ".join(player_map[pid].web_name for pid in sq.bench_ids)
            sections.append(
                f"## {sq.display_title}\n"
                f"**Starting XI:** {xi_names}  \n"
                f"**Bench:** {bench_names}\n\n"
                f"{sq.narrative_report}"
            )

        full_report = "\n".join(header_lines) + "\n\n---\n\n".join(sections) + "\n"
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = report_filename or f"gw_{gw:02d}_scouting_report.md"
        (output_dir / filename).write_text(full_report, encoding="utf-8")
        return full_report
