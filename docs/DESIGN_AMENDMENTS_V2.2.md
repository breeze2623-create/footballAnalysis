# Design Amendments V2.2

Response to independent design audit ([Independent design audit](bc-e964aaa8-590f-57a3-a02d-7ae16e674577)) — VERDICT was **FAIL**.

## Non-negotiable integrity rules

1. **Missing ≠ zero.** Absent ratings/metrics stay `null` with `missing_reason`. Invented `0.0` Actual is FAIL.
2. **Phase legality.**  
   - scout/pre: Long (+ Expected when opponent context)  
   - live: Long + Expected + provisional Actual (+ elapsed minutes)  
   - post: Long + Expected + Actual (participants) + UpdatedLong only when Actual observed
3. **Nonparticipants.** No FT row / no observation ⇒ `updated_long=null`, `missing_reason=not_observed` — never identity-update as if seen.
4. **UpdatedLong naming.** Offline blend is `minute_weighted_blend` (reproducible prior+observation mix). Do **not** label it Bayesian unless a real posterior exists. Full re-analyze remains the preferred overwrite path.
5. **Delivery approval.** `APPROVED` requires validation `STATUS=PASS` (zero FAIL **and** zero unresolved NEEDS_REVIEW). `NEEDS_REVIEW` may generate artifacts but cannot be shipped as approved.
6. **Evidence.** Insight evidence must include at least one numeric anchor and a `source` path/field. Empty `{}` is FAIL.
7. **Crosscheck.** `weak` ⇒ NEEDS_REVIEW; `conflict` ⇒ blocks APPROVED; placeholder opponent text is not evidence.
8. **Manual veto.** Structured workflow fields (status/reviewer/notes) required on every brief; unchecked items keep delivery at NEEDS_REVIEW until cleared offline.

## Deferred (tracked, not rubber-stamped as done)

- Role-split radars (GK/CB/FB/DM/AM/W/ST) with league cohort percentiles  
- Calibrated Expected using projected XI + venue + channel matchups  
- Multi-fixture adversarial golden set beyond Milan–Parma  

These remain **explicit gaps**; gates must fail closed when integrity rules above are violated.

## Validate false-green closure (impl-audit follow-up)

`validate_brief` must refuse hollow payloads even when MetricCards are locally well-formed:

- roster too thin; insights `<3`; team radars `<2`; player radars `<8`; missing ability-first sections
- live: Actual rating coverage + Actual radar overlays + `appendix.provisional=True`
- post: four-state rating coverage + Actual/UpdatedLong radar overlays for observed players only
- `require_actual=True` is a real MetricCard FAIL (not a no-op)
- adversarial suite: `tests/test_adversarial_integrity.py`
- code harness: `python -m src.cli strict-accept` → `outputs/briefs/strict_acceptance_harness_ac_milan_vs_parma.json`
