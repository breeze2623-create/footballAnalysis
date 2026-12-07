# GitHub Copilot / VS Code Instructions

Please follow the unified instructions in [`AGENTS.md`](../AGENTS.md).

## Core Workflow
- Sync & verify data: `./scripts/run_agent.sh sync --team ac_milan --limit 15` then `./scripts/run_agent.sh verify --team ac_milan`
- Full MECE analysis (JSON + SVG/PNG radar charts + Markdown + standalone HTML): `./scripts/run_agent.sh analyze --team ac_milan`
- Pre-match expected radar: `./scripts/run_agent.sh match --team ac_milan --mode preview`
- Post-match actual + adjusted radar: `./scripts/run_agent.sh match --team ac_milan --mode review`
- Regression tests: `pytest -v`

## Non-Negotiable Constraints
- Never modify mathematical formulas in `src/engine1_talent.py` or `src/engine2_fatigue.py`.
- Never fabricate metrics; cite only deterministic outputs from `outputs/`.
- Always output MECE **radar charts + detailed tables** (pre-match must show Expected Value on radar; post-match must show Match Actual + Post-Match Adjusted Value on radar) and append the 10th manual veto checklist.
