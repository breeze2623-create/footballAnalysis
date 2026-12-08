# GitHub Copilot / VS Code Instructions

Please follow the unified instructions in [`AGENTS.md`](../AGENTS.md) (Engine Layer vs Application Layer separation).

## Core Workflow
- Full-stack environment & IDE self-check: `./scripts/run_agent.sh doctor --team ac_milan`
- Sync & verify data: `./scripts/run_agent.sh sync --team ac_milan --limit 15` then `./scripts/run_agent.sh verify --team ac_milan` (optional league corpus: `./scripts/run_agent.sh sync-corpus --team ac_milan`)
- Full MECE analysis (Engine 1 + Engine 2 + Engine 2.5 ML readiness; JSON + SVG/PNG radar & quadrant charts + Markdown + standalone HTML): `./scripts/run_agent.sh analyze --team ac_milan`
- Standalone pre-match briefing (Expected radar + V2.1/Engine 2.5 orthogonal multipliers + rotation): `./scripts/run_agent.sh match --team ac_milan --mode preview`
- Standalone post-match review (Actual + Adjusted radar + causal player physical audit): `./scripts/run_agent.sh match --team ac_milan --mode review`
- Engine 2.5 walk-forward backtest: `./scripts/run_agent.sh backtest-fatigue --team ac_milan`
- Regression tests: `pytest -v`

## Non-Negotiable Constraints
- Never modify mathematical formulas in `src/engine1_talent.py` or `src/engine2_fatigue.py`.
- Never fabricate metrics; cite only deterministic outputs from `outputs/`.
- Always output MECE **radar/quadrant charts + detailed tables** and append the 10th manual veto checklist (excluded from all algorithms, including Engine 2.5 ML features).
