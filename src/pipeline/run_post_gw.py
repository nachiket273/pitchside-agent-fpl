from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from schemas.player_state import DraftSquad, PlayerState
from src.agents.retrospective import RetrospectiveEvaluator
from src.ingestion.fpl_api import FPLIngestionClient

console = Console()


async def run_post_gw_pipeline(
    gameweek: int,
    offline: bool = False,
    dry_run: bool = False,
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    weights_path: Path = Path("config/weights.yaml"),
) -> Path:
    """Executes the Post-Gameweek error attribution and bounded weight tuning loop."""
    fpl_client = FPLIngestionClient(raw_dir=raw_dir)
    evaluator = RetrospectiveEvaluator(weights_path=weights_path)

    console.rule(
        f"[bold magenta]Pitchside Agent FPL — Post-Gameweek {gameweek} Retrospective"
    )

    players_path = processed_dir / f"gw_{gameweek:02d}_players.json"
    drafts_path = processed_dir / f"gw_{gameweek:02d}_drafts.json"

    players = [
        PlayerState.model_validate(item)
        for item in json.loads(players_path.read_text(encoding="utf-8"))
    ]
    raw_drafts = json.loads(drafts_path.read_text(encoding="utf-8"))
    drafts = {k: DraftSquad.model_validate(v) for k, v in raw_drafts.items()}

    if offline:
        live_data = fpl_client.load_event_live_from_archive(gameweek)
    else:
        live_data = await fpl_client.fetch_event_live(gameweek)

    report = evaluator.evaluate_gameweek(
        gameweek=gameweek,
        players=players,
        drafts=drafts,
        live_event_data=live_data,
        apply_updates=not dry_run,
    )

    retro_out = processed_dir / f"gw_{gameweek:02d}_retrospective.json"
    retro_out.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    results_table = Table(title=f"GW{gameweek} Predicted vs. Actual Squad Performance")
    results_table.add_column("Draft Profile", style="cyan")
    results_table.add_column("Predicted XI xP", justify="right")
    results_table.add_column("Actual XI Points", justify="right", style="bold green")

    for profile_key, metrics in report.squad_results.items():
        results_table.add_row(
            profile_key,
            f"{metrics['predicted']:.2f}",
            f"{metrics['actual']:.0f}",
        )
    console.print(results_table)

    if report.applied_weight_deltas:
        console.print(
            "[bold yellow]Applied Bounded Weight Updates:[/bold yellow]",
            report.applied_weight_deltas,
        )
    else:
        console.print(
            "[dim]No weight updates triggered (errors within noise tolerance).[/dim]"
        )

    return retro_out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Pitchside Post-Gameweek Retrospective Loop"
    )
    parser.add_argument(
        "--gw", type=int, required=True, help="Completed FPL Gameweek number"
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use archived gw_XX_live.json"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute attribution without modifying weights.yaml",
    )
    args = parser.parse_args()

    asyncio.run(
        run_post_gw_pipeline(
            gameweek=args.gw,
            offline=args.offline,
            dry_run=args.dry_run,
        )
    )


if __name__ == "__main__":
    main()
