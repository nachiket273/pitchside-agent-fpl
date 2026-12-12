[![CI](https://img.shields.io/github/actions/workflow/status/nachiket273/pitchside-agent-fpl/ci.yml?branch=main&label=CI&logo=github)](https://github.com/nachiket273/pitchside-agent-fpl/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fnachiket273%2Fpitchside-agent-fpl%2Fmain%2Fpyproject.toml&logo=python&logoColor=white)](https://github.com/nachiket273/pitchside-agent-fpl/blob/main/pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/)
[![Last Commit](https://img.shields.io/github/last-commit/nachiket273/pitchside-agent-fpl?logo=git&logoColor=white)](https://github.com/nachiket273/pitchside-agent-fpl/commits/main)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# ⚽ Pitchside Agent FPL

A self-hosted, neuro-symbolic **Fantasy Premier League (FPL) Decision Engine** powered by **SciPy HiGHS Mixed-Integer Linear Programming (MILP)**, calibrated expected-points (`xP`) modeling, local **Ollama** qualitative sentiment analysis, and an automated **Post-Gameweek Retrospective** learning loop.

Designed to run **100% locally with zero API budget** on consumer GPUs (e.g., 6 GB VRAM) while enforcing strict official FPL budget, squad, club, and chip constraints.

---

## Key Capabilities

1. **Calibrated Quantitative Scout (`src/agents/quant_scout.py`)**
   - Combines official FPL `ep_next`, per-90 `xG`/`xA`, FDR-calibrated clean-sheet probability curves, Poisson-implied goal/assist probabilities, minutes reliability damping, 14-day workload fatigue decay (`>= 240 mins`), and club form/league standing nudges.
   - Outputs single-GW `baseline_xp_mean`, 5-GW `baseline_xp_horizon`, and volatility `baseline_xp_sigma`.

2. **Qualitative News Sentinel (`src/agents/news_sentinel.py`)**
   - Ingests official FPL injury notes and football RSS feeds (`src/ingestion/news_scraper.py`).
   - Uses a local Ollama model (`qwen2.5:7b-instruct` via OpenAI-compatible API) to produce bounded `QualitativeModifier` multipliers (`minutes_risk_multiplier`, `morale_tactical_multiplier`, `risk_tags`) with strict per-call timeouts and VRAM-capped context windows.

3. **Exact MILP Portfolio & Personal Squad Optimizers (`src/optimizer/`)**
   - **Pre-GW Draft Portfolios (`milp_solver.py`):** Generates three distinct 15-man squads from a £100.0m budget:
     - **Option A — The Shield:** High-floor, Effective Ownership (EO)-anchored template.
     - **Option B — The Spear:** High-ceiling (`90th percentile`) differential hunter.
     - **Option C — The Horizon:** 5-Gameweek fixture-swing optimizer.
   - **Personal Squad Transfer & Chip Optimizer (`transfer_solver.py`):** Evaluates **Hold (0 FT)**, **Free Transfers (1–5 FT, 0 hit)**, **Paid Hits (-4 / -8)**, and **Chip Triggers** (`Triple Captain`, `Bench Boost`, `Free Hit`, `Wildcard`) against your real selling prices (`selling_price <= now_cost`) and bank balance.

4. **Chief Analyst Narrator (`src/agents/narrator.py`)**
   - Synthesizes solver-verified squads into concise Markdown scouting briefings grounded strictly in the provided roster metrics, with automatic entity-drift detection and deterministic fallback reports.

5. **Post-GW Retrospective & Bounded Weight Tuning (`src/agents/retrospective.py`)**
   - Compares projected xP against live Gameweek results (`/api/event/{gw}/live/`), separates **finishing variance (noise)** from **minutes/rotation** and **tactical/morale** misses, and applies bounded EMA updates to `config/weights.yaml`.

---

## Repository Structure

```text
pitchside-agent-fpl/
├── config/
│   ├── my_team.yaml            # Personal squad IDs, selling prices, bank, FTs, and chip thresholds
│   ├── solver_profiles.yaml    # Squad constraints (2/5/5/3, max 3/club) & 3 MILP profile objectives
│   ├── sources.yaml            # Local Ollama endpoint, model name, timeouts, and RSS feeds
│   └── weights.yaml            # Feature weights & risk parameters updated by post-GW retrospectives
├── data/
│   ├── raw/                    # Archived GW snapshots (gw_<gw>_bootstrap.json, fixtures, news, live)
│   └── processed/
│       ├── gw_<gw>_*.json/.md  # Pre-GW standalone 3-portfolio outputs & retrospective reports
│       └── my_team/            # Isolated personal squad action plans & Wildcard/FH reports
├── schemas/
│   └── player_state.py         # Pydantic v2 models (PlayerState, DraftSquad, TransferActionPlan, etc.)
├── src/
│   ├── agents/                 # quant_scout.py, news_sentinel.py, narrator.py, retrospective.py
│   ├── ingestion/              # fpl_api.py (live fetch, offline cache, manager sync) & news_scraper.py
│   ├── optimizer/              # milp_solver.py & transfer_solver.py (SciPy HiGHS with pool pruning)
│   └── pipeline/               # run_pre_gw.py, run_my_team.py, run_post_gw.py
└── tests/                      # Unit & end-to-end offline pipeline tests (pytest)
```
---

## Setup & Installation
1. Prerequisites
```text
- Python 3.12+ (managed via uv or standard venv)
- Ollama running locally on http://localhost:11434
```

2. Install Dependencies
```Bash
uv venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux / macOS

uv pip install -e ".[dev]"
```
Usage Workflows
1. Personal Squad Transfer, Hit & Chip Action Plan (run_my_team.py)
Sync your public FPL squad picks, bank, and available chips into config/my_team.yaml, then run the optimizer:
```bash
# Live fetch + sync your public FPL Manager ID before optimizing
python -m src.pipeline.run_my_team --gw 15 --sync-id YOUR_MANAGER_ID

# Run 100% offline from archived snapshots in data/raw/
python -m src.pipeline.run_my_team --gw 15 --offline

# Force Wildcard or Free Hit evaluation to generate 3 full-squad drafts
python -m src.pipeline.run_my_team --gw 15 --offline --force-chip wildcard
```
```text
Note:- on Selling Prices: FPL's public API exposes current market prices (now_cost) rather than private purchase prices. If any player in your squad has risen by £0.2m+, update their exact selling_price in config/my_team.yaml (selling_price is strictly clamped <= now_cost to prevent phantom budgets).

Outputs (isolated in data/processed/my_team/):

data/processed/my_team/gw_<gw>_my_team_plan.json

data/processed/my_team/gw_<gw>_my_team_scouting_report.md (when Wildcard or Free Hit is triggered)
```
2. Pre-Gameweek Standalone 3-Portfolio Briefing (run_pre_gw.py)
Generates three £100.0m standalone draft squads (Shield, Spear, Horizon) and a comparative scouting report:

```bash
# Live Friday deadline run
python -m src.pipeline.run_pre_gw --gw 15

# Offline run using cached data/raw/ snapshots
python -m src.pipeline.run_pre_gw --gw 15 --offline
```
```text
Outputs (in data/processed/):

data/processed/gw_<gw>_players.json

data/processed/gw_<gw>_drafts.json

data/processed/gw_<gw>_scouting_report.md
```
3. Post-Gameweek Retrospective & Weight Calibration (run_post_gw.py)
After the final match of a Gameweek finishes, evaluate prediction accuracy and apply bounded EMA updates to config/weights.yaml:

```bash
# Fetch live GW points, score drafts, and update config/weights.yaml
python -m src.pipeline.run_post_gw --gw 15

# Offline dry-run (scores archived gw_<gw>_live.json without modifying config/weights.yaml)
python -m src.pipeline.run_post_gw --gw 15 --offline --dry-run
```
4. Running Tests & Linting
```bash
ruff check src schemas tests
pytest -v
```
## LICENSE
MIT
