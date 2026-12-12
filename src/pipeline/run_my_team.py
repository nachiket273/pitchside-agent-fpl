from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import yaml
from rich.console import Console
from rich.table import Table

from schemas.player_state import ChipName, MyTeamConfig
from src.agents.narrator import ChiefAnalystNarrator
from src.agents.news_sentinel import QualitativeSentinel
from src.agents.quant_scout import QuantScout
from src.ingestion.fpl_api import FPLIngestionClient
from src.ingestion.news_scraper import NewsScraper
from src.optimizer.transfer_solver import TransferAndChipOptimizer

console = Console()


async def run_my_team_pipeline(
    gameweek: int,
    team_config_path: Path = Path("config/my_team.yaml"),
    sync_manager_id: int | None = None,
    offline: bool = False,
    force_chip: ChipName | None = None,
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed/my_team"),
) -> Path:
    """Evaluates transfers, -4/-8 hits, and chips for your personal FPL squad."""
    t_start = time.perf_counter()
    processed_dir.mkdir(parents=True, exist_ok=True)
    fpl_client = FPLIngestionClient(raw_dir=raw_dir)

    if sync_manager_id is not None:
        console.log(
            f"[cyan]Syncing FPL Manager ID {sync_manager_id} into {team_config_path}...[/cyan]"
        )
        await fpl_client.sync_manager_team(
            manager_id=sync_manager_id,
            target_gw=gameweek,
            output_path=team_config_path,
        )

    raw_cfg = yaml.safe_load(team_config_path.read_text(encoding="utf-8"))
    raw_cfg["gameweek"] = gameweek
    team_cfg = MyTeamConfig.model_validate(raw_cfg)

    news_scraper = NewsScraper(raw_dir=raw_dir)
    quant_scout = QuantScout()
    sentinel = QualitativeSentinel()
    transfer_opt = TransferAndChipOptimizer()
    narrator = ChiefAnalystNarrator()

    console.rule(f"[bold green]Pitchside Manager Assistant — GW{gameweek} Action Plan")

    t0 = time.perf_counter()
    console.log("[cyan]1/4 Loading GW snapshots & scoring player pool...[/cyan]")
    if offline:
        bootstrap, fixtures = fpl_client.load_from_archive(gameweek)
        rss_articles = news_scraper.load_rss_from_archive(gameweek)
    else:
        bootstrap, fixtures = await fpl_client.fetch_and_archive(gameweek)
        rss_articles = await news_scraper.fetch_rss_articles(gameweek)

    players = fpl_client.build_player_states(bootstrap, fixtures, target_gw=gameweek)
    players = quant_scout.score_all(players)
    console.log(
        f"[green]✓[/green] Scored {len(players)} players ({time.perf_counter() - t0:.1f}s)"
    )

    t1 = time.perf_counter()
    console.log("[cyan]2/4 Running Qualitative News Sentinel...[/cyan]")
    news_ctx = news_scraper.build_player_news_context(players, bootstrap, rss_articles)
    try:
        players = await asyncio.wait_for(
            sentinel.enrich_players(players, news_ctx),
            timeout=90.0,
        )
        console.log(
            f"[green]✓[/green] Qualitative enrichment complete ({time.perf_counter() - t1:.1f}s)"
        )
    except TimeoutError:
        console.log(
            "[yellow]⚠ Qualitative Sentinel timed out at 60s; proceeding with baseline modifiers.[/yellow]"
        )

    t2 = time.perf_counter()
    console.log("[cyan]3/4 Solving MILP transfer, hit & chip evaluations...[/cyan]")
    briefing = transfer_opt.evaluate_manager_options(
        players=players,
        team_cfg=team_cfg,
        force_chip=force_chip,
    )
    console.log(
        f"[green]✓[/green] MILP optimization complete ({time.perf_counter() - t2:.1f}s)"
    )

    player_map = {p.player_id: p for p in players}

    # Display Comparison Table immediately before LLM narration
    table = Table(
        title=f"GW{gameweek} Manager Transfer & Hit Comparison (Bank: £{team_cfg.bank:.1f}m | FT: {team_cfg.free_transfers})"
    )
    table.add_column("Option", style="cyan")
    table.add_column("Transfers & Hits")
    table.add_column("Net GW xP", justify="right", style="bold green")
    table.add_column("5-GW xP", justify="right")
    table.add_column("Captain (C)")

    plans = [briefing.hold_plan, briefing.free_transfer_plan]
    if briefing.hit_transfer_plan is not None:
        plans.append(briefing.hit_transfer_plan)

    for plan in plans:
        moves_str = (
            ", ".join(f"{m.out_web_name} -> {m.in_web_name}" for m in plan.moves)
            if plan.moves
            else "Roll FT (No transfers)"
        )
        hit_tag = f" (-{plan.point_hit_cost} hit)" if plan.hits_taken > 0 else ""
        cap_name = player_map[plan.resulting_squad.captain_id].web_name
        table.add_row(
            plan.plan_label,
            f"{moves_str}{hit_tag}",
            f"{plan.net_xp_next_1:.2f}",
            f"{plan.net_xp_next_5:.1f}",
            cap_name,
        )
    console.print(table)
    console.print(
        f"[bold yellow]Chip Recommendation:[/bold yellow] {briefing.recommended_chip.upper()} — {briefing.chip_rationale}"
    )

    # If Wildcard or Free Hit is active/recommended, generate the 3 full-squad drafts + report
    if briefing.chip_three_drafts is not None:
        t3 = time.perf_counter()
        console.log(
            "[cyan]4/4 Generating 3 Wildcard/Free-Hit Draft Portfolios via local LLM...[/cyan]"
        )
        try:
            await asyncio.wait_for(
                narrator.generate_weekly_briefing(
                    drafts=briefing.chip_three_drafts,  # type: ignore[arg-type]
                    players=players,
                    output_dir=processed_dir,
                ),
                timeout=90.0,
            )
            console.log(
                f"[green]✓[/green] Scouting report generated ({time.perf_counter() - t3:.1f}s)"
            )
        except TimeoutError:
            console.log(
                "[yellow]⚠ Narrator timed out at 90s; saving structured JSON plan.[/yellow]"
            )

    out_path = processed_dir / f"gw_{gameweek:02d}_my_team_plan.json"
    out_path.write_text(
        json.dumps(briefing.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    console.log(
        f"[bold green]Saved personal action plan:[/bold green] {out_path} "
        f"(total elapsed: {time.perf_counter() - t_start:.1f}s)"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Pitchside Personal Squad Transfer & Chip Optimizer"
    )
    parser.add_argument("--gw", type=int, required=True, help="Target FPL Gameweek")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/my_team.yaml"),
        help="Path to my_team.yaml",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use archived data/raw snapshots"
    )
    parser.add_argument(
        "--force-chip",
        choices=["wildcard", "free_hit", "triple_captain", "bench_boost"],
        default=None,
        help="Force evaluation of a specific chip (e.g. --force-chip wildcard)",
    )
    parser.add_argument(
        "--sync-id",
        type=int,
        default=None,
        help="Optional public FPL Manager ID to sync picks, bank, and chips before optimizing",
    )
    args = parser.parse_args()

    asyncio.run(
        run_my_team_pipeline(
            gameweek=args.gw,
            team_config_path=args.config,
            sync_manager_id=args.sync_id,
            offline=args.offline,
            force_chip=args.force_chip,
        )
    )


if __name__ == "__main__":
    main()
