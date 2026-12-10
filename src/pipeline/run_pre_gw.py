from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.agents.narrator import ChiefAnalystNarrator
from src.agents.news_sentinel import QualitativeSentinel
from src.agents.quant_scout import QuantScout
from src.ingestion.fpl_api import FPLIngestionClient
from src.ingestion.news_scraper import NewsScraper
from src.optimizer.milp_solver import MILPSquadOptimizer

console = Console()


async def run_pre_gw_pipeline(
    gameweek: int,
    offline: bool = False,
    budget_override: float | None = None,
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
) -> Path:
    """Executes the full Pre-Gameweek ingestion, scoring, MILP optimization, and narration flow."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    fpl_client = FPLIngestionClient(raw_dir=raw_dir)
    news_scraper = NewsScraper(raw_dir=raw_dir)
    quant_scout = QuantScout()
    sentinel = QualitativeSentinel()
    optimizer = MILPSquadOptimizer()
    narrator = ChiefAnalystNarrator()

    console.rule(f"[bold cyan]Pitchside Agent FPL — Pre-Gameweek {gameweek} Pipeline")

    # 1. Data Ingestion
    if offline:
        console.print(
            f"[yellow]Loading archived raw snapshots for GW{gameweek}...[/yellow]"
        )
        bootstrap, fixtures = fpl_client.load_from_archive(gameweek)
        rss_articles = news_scraper.load_rss_from_archive(gameweek)
    else:
        console.print(
            f"[green]Fetching live FPL API & RSS feeds for GW{gameweek}...[/green]"
        )
        bootstrap, fixtures = await fpl_client.fetch_and_archive(gameweek)
        rss_articles = await news_scraper.fetch_rss_articles(gameweek)

    # 2. Quantitative Baseline Scoring
    players = fpl_client.build_player_states(bootstrap, fixtures, target_gw=gameweek)
    players = quant_scout.score_all(players)
    console.print(
        f"Scored baseline xP for [bold]{len(players)}[/bold] eligible players."
    )

    # 3. Qualitative Sentinel Enrichment
    news_ctx = news_scraper.build_player_news_context(players, bootstrap, rss_articles)
    console.print(
        f"Matched active press/injury snippets for [bold]{len(news_ctx)}[/bold] players."
    )
    players = await sentinel.enrich_players(players, news_ctx)

    # Persist unified PlayerState snapshot for Tuesday's Retrospective Agent
    players_out = processed_dir / f"gw_{gameweek:02d}_players.json"
    players_out.write_text(
        json.dumps([p.model_dump(mode="json") for p in players], indent=2),
        encoding="utf-8",
    )

    # 4. Deterministic MILP Optimization across all 3 strategic profiles
    drafts = optimizer.solve_all_profiles(
        players=players,
        gameweek=gameweek,
        budget_override=budget_override,
    )

    # 5. Chief Analyst Narration & Briefing Export
    await narrator.generate_weekly_briefing(
        drafts=drafts,
        players=players,
        output_dir=processed_dir,
    )

    drafts_out = processed_dir / f"gw_{gameweek:02d}_drafts.json"
    drafts_out.write_text(
        json.dumps({k: v.model_dump(mode="json") for k, v in drafts.items()}, indent=2),
        encoding="utf-8",
    )

    # Terminal Summary Table
    player_map = {p.player_id: p for p in players}
    summary = Table(title=f"GW{gameweek} Generated Draft Portfolios")
    summary.add_column("Draft Profile", style="cyan")
    summary.add_column("Cost", justify="right")
    summary.add_column("Projected XI xP", justify="right", style="green")
    summary.add_column("Captain (C)", style="bold")
    summary.add_column("Vice-Captain (VC)")

    for sq in drafts.values():
        summary.add_row(
            sq.display_title,
            f"£{sq.total_cost:.1f}m",
            f"{sq.projected_starting_xp:.2f}",
            player_map[sq.captain_id].web_name,
            player_map[sq.vice_captain_id].web_name,
        )
    console.print(summary)
    console.print(
        f"[bold green]Saved scouting report:[/bold green] {processed_dir / f'gw_{gameweek:02d}_scouting_report.md'}"
    )
    return drafts_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Pitchside Pre-Gameweek FPL Pipeline"
    )
    parser.add_argument(
        "--gw", type=int, required=True, help="Target FPL Gameweek number"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use archived data/raw snapshots"
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=None,
        help="Optional team budget override (e.g. 101.5)",
    )
    args = parser.parse_args()

    asyncio.run(
        run_pre_gw_pipeline(
            gameweek=args.gw,
            offline=args.offline,
            budget_override=args.budget,
        )
    )


if __name__ == "__main__":
    main()
