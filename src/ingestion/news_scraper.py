from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import feedparser
import httpx
import yaml

from schemas.player_state import PlayerState

# Maps common club names in headlines to FPL 3-letter team codes
TEAM_ALIASES: dict[str, str] = {
    "arsenal": "ARS",
    "aston villa": "AVL",
    "villa": "AVL",
    "bournemouth": "BOU",
    "brentford": "BRE",
    "brighton": "BHA",
    "chelsea": "CHE",
    "crystal palace": "CRY",
    "palace": "CRY",
    "everton": "EVE",
    "fulham": "FUL",
    "ipswich": "IPS",
    "leicester": "LEI",
    "liverpool": "LIV",
    "manchester city": "MCI",
    "man city": "MCI",
    "manchester united": "MUN",
    "man utd": "MUN",
    "newcastle": "NEW",
    "nottingham forest": "NFO",
    "forest": "NFO",
    "southampton": "SOU",
    "tottenham": "TOT",
    "spurs": "TOT",
    "west ham": "WHU",
    "wolves": "WOL",
    "wolverhampton": "WOL",
}


class NewsScraper:
    """Collects official FPL player news and Premier League RSS press headlines."""

    def __init__(
        self,
        sources_path: Path = Path("config/sources.yaml"),
        raw_dir: Path = Path("data/raw"),
    ) -> None:
        self.feeds = yaml.safe_load(sources_path.read_text()).get("news_feeds", [])
        self.raw_dir = raw_dir
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    async def fetch_rss_articles(self, gameweek: int) -> list[dict[str, str]]:
        """Fetches RSS feeds concurrently and archives raw headlines/summaries."""
        articles: list[dict[str, str]] = []
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            for feed_cfg in self.feeds:
                try:
                    resp = await client.get(feed_cfg["url"])
                    resp.raise_for_status()
                    parsed = feedparser.parse(resp.text)
                    for entry in parsed.entries[:25]:
                        articles.append(
                            {
                                "source": feed_cfg["name"],
                                "title": str(entry.get("title", "")).strip(),
                                "summary": str(entry.get("summary", ""))[:500].strip(),
                            }
                        )
                except (httpx.HTTPError, OSError, ValueError) as e:
                    # Non-fatal: continue with remaining feeds if one RSS endpoint is down
                    # Log the error for visibility
                    print(
                        f"Failed to fetch {feed_cfg['name']} RSS feed: {feed_cfg['url']} with error: {resp.status_code if 'resp' in locals() else 'N/A'}"
                    )
                    print(f"Exception: {e}")
                    continue

        (self.raw_dir / f"gw_{gameweek:02d}_news.json").write_text(
            json.dumps(articles, indent=2)
        )
        return articles

    def load_rss_from_archive(self, gameweek: int) -> list[dict[str, str]]:
        path = self.raw_dir / f"gw_{gameweek:02d}_news.json"
        if not path.exists():
            return []
        return json.loads(path.read_text())

    @staticmethod
    def build_player_news_context(
        players: list[PlayerState],
        bootstrap: dict[str, Any],
        rss_articles: list[dict[str, str]],
    ) -> dict[int, list[str]]:
        """Maps official FPL injury strings and relevant RSS snippets to each player_id."""
        fpl_news_by_id: dict[int, str] = {
            int(el["id"]): str(el.get("news", "")).strip()
            for el in bootstrap.get("elements", [])
            if str(el.get("news", "")).strip()
        }

        context_map: dict[int, list[str]] = {}
        for p in players:
            snippets: list[str] = []
            if p.player_id in fpl_news_by_id:
                snippets.append(f"[FPL Official] {fpl_news_by_id[p.player_id]}")

            # Match player surname (min 4 chars to avoid false positives like 'Son' or 'Hee')
            surname = p.web_name.lower()
            surname_pattern = (
                re.compile(rf"\b{re.escape(surname)}\b") if len(surname) >= 4 else None
            )

            for art in rss_articles:
                blob = f"{art['title']} {art['summary']}".lower()
                player_hit = bool(surname_pattern and surname_pattern.search(blob))
                team_hit = any(
                    alias in blob and code == p.team_short
                    for alias, code in TEAM_ALIASES.items()
                )
                if player_hit or (
                    team_hit
                    and any(
                        kw in blob
                        for kw in (
                            "injury",
                            "manager",
                            "sacked",
                            "press conference",
                            "doubt",
                            "ruled out",
                            "fitness",
                        )
                    )
                ):
                    snippets.append(
                        f"[{art['source']}] {art['title']}: {art['summary'][:180]}"
                    )

            if snippets:
                # Cap to top 4 most relevant snippets to keep local LLM context tight
                context_map[p.player_id] = snippets[:4]

        return context_map
