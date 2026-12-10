from __future__ import annotations

from pathlib import Path

import yaml
from openai import AsyncOpenAI, OpenAIError
from pydantic import ValidationError

from schemas.player_state import PlayerState, QualitativeModifier

SENTINEL_SYSTEM_PROMPT = """You are a disciplined Fantasy Premier League (FPL) Qualitative Sentinel.
Analyze the provided official FPL injury note and press/team news snippets for a single Premier League player.
Output ONLY a valid JSON object matching the QualitativeModifier schema:
- minutes_risk_multiplier: float between 0.0 and 1.10 (1.0 = normal nailed starter; 0.50-0.85 = injury doubt, late fitness test, or heavy rotation risk; 0.0 = ruled out; 1.05 = returning key starter expected to play 90).
- morale_tactical_multiplier: float between 0.80 and 1.25 (1.0 = neutral; >1.05 = strong new manager bounce, favorable tactical shift, or high confidence; <0.95 = dressing room unrest, manager fallout, or defensive crisis).
- confidence: float between 0.0 and 1.0 reflecting how concrete the news is.
- risk_tags: short snake_case tags (e.g. ["hamstring_doubt", "rotation_risk", "new_manager_bounce"]).
- evidence_summary: 1-2 factual sentences grounded strictly in the provided text (max 280 chars).
If the news is vague or routine, stay close to 1.0."""


class QualitativeSentinel:
    """Uses a local OpenAI-compatible LLM (Ollama/llama.cpp) to score qualitative modifiers."""

    def __init__(
        self,
        sources_path: Path = Path("config/sources.yaml"),
        client: AsyncOpenAI | None = None,
    ) -> None:
        llm_cfg = yaml.safe_load(sources_path.read_text())["llm"]
        self.model: str = llm_cfg["model"]
        self.temperature: float = float(llm_cfg.get("temperature", 0.1))
        self.client = client or AsyncOpenAI(
            base_url=llm_cfg["base_url"],
            api_key=llm_cfg.get("api_key", "ollama"),
            timeout=float(llm_cfg.get("timeout_seconds", 60)),
        )

    async def evaluate_player(
        self, player: PlayerState, news_snippets: list[str]
    ) -> QualitativeModifier:
        """Scores a single player's news context into a bounded QualitativeModifier."""
        if not news_snippets:
            return QualitativeModifier()

        user_prompt = (
            f"Player: {player.full_name} ({player.team_short}, {player.position.value})\n"
            f"Official FPL Status: {player.status.value} (Chance of playing: {player.chance_of_playing}%)\n"
            f"Recent 14d Minutes: {player.quant.mins_last_14_days}\n"
            f"News Snippets:\n" + "\n".join(f"- {s}" for s in news_snippets)
        )

        try:
            completion = await self.client.beta.chat.completions.parse(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": SENTINEL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=QualitativeModifier,
            )
            parsed = completion.choices[0].message.parsed
            if parsed is not None:
                return parsed
        except (OpenAIError, OSError, ValidationError, ValueError) as exc:
            # Graceful degradation: never crash the Friday pipeline if local LLM fails
            return QualitativeModifier(
                minutes_risk_multiplier=1.0,
                morale_tactical_multiplier=1.0,
                confidence=0.0,
                risk_tags=["llm_fallback"],
                evidence_summary=f"Neutral fallback applied ({type(exc).__name__})."[
                    :280
                ],
            )

        return QualitativeModifier()

    async def enrich_players(
        self,
        players: list[PlayerState],
        news_context: dict[int, list[str]],
        max_candidates: int = 60,
    ) -> list[PlayerState]:
        """Evaluates players with active news or top baseline xP; leaves others at neutral 1.0."""
        ranked = sorted(players, key=lambda p: p.quant.baseline_xp_mean, reverse=True)
        top_ids = {p.player_id for p in ranked[:max_candidates]}

        for player in players:
            snippets = news_context.get(player.player_id, [])
            if snippets and (
                player.player_id in top_ids or player.chance_of_playing < 100
            ):
                player.qual = await self.evaluate_player(player, snippets)

        return players
