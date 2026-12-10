[![CI](https://img.shields.io/github/actions/workflow/status/nachiket273/pitchside-agent-fpl/ci.yml?branch=main&label=CI&logo=github)](https://github.com/nachiket273/pitchside-agent-fpl/actions/workflows/ci.yml)
[![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fnachiket273%2Fpitchside-agent-fpl%2Fmain%2Fpyproject.toml&logo=python&logoColor=white)](https://github.com/nachiket273/pitchside-agent-fpl/blob/main/pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Pydantic v2](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/pydantic/pydantic/main/docs/badge/v2.json)](https://docs.pydantic.dev/)
[![Last Commit](https://img.shields.io/github/last-commit/nachiket273/pitchside-agent-fpl?logo=git&logoColor=white)](https://github.com/nachiket273/pitchside-agent-fpl/commits/main)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# ⚽ pitchside-agent-fpl

A local-first, multi-agent Fantasy Premier League (FPL) decision engine that fuses **quantitative market signals**, **qualitative locker-room intelligence**, and **deterministic Mixed-Integer Linear Programming (MILP)** to generate three distinct weekly draft strategies—complete with a self-tuning post-gameweek retrospective loop.

---

## 🎯 Why This Exists
Standard FPL solvers rely solely on trailing box-score metrics (`xG`, `xA`, past points) and treat players in isolation. Meanwhile, pure LLM approaches hallucinate budgets, violate team limits, and overreact to single-week noise.

**Pitchside FPL Agent** solves both problems by separating concerns:
1. **Agents estimate context; math picks the team.** Local LLMs extract structured risk/morale multipliers from press conferences and news, while a deterministic MILP solver guarantees 100% legal squads under exact budget and formation constraints.
2. **Three distinct strategic portfolios.** Every run outputs three optimized drafts tailored to different risk appetites rather than a single rigid template.
3. **Noise-filtered self-tuning.** A post-gameweek Retrospective Agent separates bad finishing luck from genuine model blind spots, applying bounded updates to feature weights.

---

## 📊 Signal Architecture

Beyond standard FPL API metrics, the pipeline ingests four orthogonal signal layers:
* **Market Wisdom:** Implied anytime goalscorer & clean-sheet probabilities from bookmaker odds, plus Top 10k Effective Ownership (EO).
* **Tactical & Set-Piece Context:** Penalty/corner hierarchies, defensive zone vulnerabilities, and fixture congestion.
* **Fatigue & Rotation Risk:** 14-day cumulative minutes, midweek European travel load, and manager rotation tendencies.
* **Morale & Sentiment Modifiers:** NLP scoring of manager pressers, injury return timelines, contract friction, and "new manager bounce" effects.

---

## 🧩 The Three Draft Options

Every pre-deadline run (`run_pre_gw.py`) produces three validated 15-man squads, starting XIs, captaincy picks, and a comparative Markdown scouting report:

| Draft Profile | Optimization Objective | Best Used When... |
| :--- | :--- | :--- |
| **Option A: The Shield (Floor)** | Maximizes median $xP$ anchored by Top 10k Effective Ownership. | Protecting a strong mini-league or overall rank lead. |
| **Option B: The Spear (Ceiling)** | Optimizes 90th-percentile upside, targeting low-EO differentials in high-variance fixtures. | Chasing rank or deploying a Free Hit / aggressive punt. |
| **Option C: The Horizon (Value)** | Maximizes cumulative $xP$ over a rolling 5-gameweek window while preserving transfer flexibility. | Wildcarding or planning multi-week squad structure. |

---

## 🚀 Quickstart

### 1. Prerequisites
* Python 3.11+
* A local LLM runtime (e.g., **Ollama** or **llama.cpp**) serving an instruction-tuned model (e.g., `qwen2.5:7b` or `llama3.1:8b`) with structured JSON output support.

### 2. Installation
```bash
git clone https://github.com/nachiket273/pitchside-agent-fpl.git
cd pitchside-agent-fpl
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
