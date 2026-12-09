# GitHub Copilot / VS Code Instructions

Please follow the unified instructions in [`AGENTS.md`](../AGENTS.md) (V3.1 Layered Architecture: decoupled `logs/`, categorized reusable `database/` including `opponents/` and `snapshots/`, strict `src/storage/`, `src/ingestion/`, `src/engine/`, and broadcaster-grade `src/app/` separation).

## Core Workflow
- Five-dimensional self-check: `./scripts/run_agent.sh doctor --team ac_milan`
- Sync, offline rebuild & verify: `./scripts/run_agent.sh sync --team ac_milan --limit 15`, `./scripts/run_agent.sh rebuild-db --team ac_milan`, `./scripts/run_agent.sh verify --team ac_milan` (optional corpus: `./scripts/run_agent.sh sync-corpus --team ac_milan`)
- Full MECE analysis (Engine 1 + Engine 2 + Engine 2.5 ML readiness + broadcaster match intel; JSON + SVG/PNG charts + Markdown + standalone HTML): `./scripts/run_agent.sh analyze --team ac_milan`
- Standalone broadcaster pre-match briefing (60s Cue Sheet + per-player expectations + bidirectional 5-axis tactics with automatic opponent DB hydration + Poisson/Dixon-Coles scoreline matrix & 3-scenario playbooks + frozen snapshot): `./scripts/run_agent.sh match --team ac_milan --mode preview`
- Standalone broadcaster post-match review (Verdict + 4-6 Insights + tactical/player highlights & flaws + pre-vs-post snapshot reconciliation + zero-leakage player over/underperformer diverging bar chart & root causes + causal physical audit + Key Data Updates ledger): `./scripts/run_agent.sh match --team ac_milan --mode review`
- Engine 2.5 walk-forward backtest & cache status: `./scripts/run_agent.sh backtest-fatigue --team ac_milan` / `./scripts/run_agent.sh cache --action status`
- Regression & architecture boundary tests: `pytest -v`

## Non-Negotiable Constraints
- Never modify mathematical formulas in `src/engine/v21/engine1_talent.py` or `src/engine/v21/engine2_fatigue.py`; patch field mappings only in `src/ingestion/fotmob_parser.py`.
- Never fabricate metrics; cite only deterministic outputs from `outputs/`.
- Always output MECE **radar/quadrant charts + detailed tables** and append the 10th manual veto checklist (excluded from all algorithms, including Engine 2.5 ML features).
