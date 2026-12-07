# Design Amendments V2.2

Response to independent design audit ([Independent design audit](bc-e964aaa8-590f-57a3-a02d-7ae16e674577)) — VERDICT was **FAIL**.

## Non-negotiable integrity rules

1. **Missing ≠ zero.** Absent ratings/metrics stay `null` with `missing_reason`. Invented `0.0` Actual is FAIL.
2. **Phase legality.**  
   - scout/pre: Long (+ Expected when opponent context)  
   - live: Long + Expected + provisional Actual (+ elapsed minutes)  
   - post: Long + Expected + Actual (participants) + UpdatedLong only when Actual observed
3. **Nonparticipants.** No FT row / no observation ⇒ `updated_long=null`, `missing_reason=not_observed` — never identity-update as if seen.
4. **UpdatedLong naming.** Offline update is a reproducible approximation, never labelled Bayesian unless a real posterior exists; full re-analyze remains the preferred overwrite path. The rule depends on what the metric is (`src/briefing/post.py::_updated_long`): rates and ratings use `minute_weighted_blend`; running totals (`finishing_xgot_minus_xg`, `gk_goals_prevented`) use `cumulative_add`, because averaging a multi-match total with a single-match value shrinks it and can move it the wrong way; the average rating is left unchanged by an appearance under 45 minutes, which is outside its definition.
5. **Delivery approval.** `APPROVED` requires validation `STATUS=PASS` (zero FAIL **and** zero unresolved NEEDS_REVIEW). `NEEDS_REVIEW` may generate artifacts but cannot be shipped as approved.
6. **Evidence.** Insight evidence must include at least one numeric anchor and a `source` path/field. Empty `{}` is FAIL.
7. **Crosscheck.** `weak` ⇒ NEEDS_REVIEW; `conflict` ⇒ blocks APPROVED; placeholder opponent text is not evidence. A claim about a side's attack is raised only when that side's own numbers prompt it (NPxG ≥ 1.35 for “creates a lot”, ≤ 1.25 for “creates little”), for either side, and is then checked against the opponent; when nothing prompts a claim the matrix says so in one explicit row. `conflict` is NEEDS_REVIEW in `validate_crosscheck`, as the agent rule and the glossary state: two long-term pictures colliding is a question for a person, not a data fault. (Until this was fixed the two attack claims were asserted for every fixture and a false one failed the whole report, so only fixtures shaped like Milan–Parma could be delivered.)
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

## Reader layer (one report, three audiences)

Detailed reports (`document_kind == "detailed_report"`, the only kind the CLI builds) must be readable by a fan, a coach and a sporting director. This is a hard gate, not a presentation nicety:

- `audience_views.{fan,coach,director}.items[]`: at least 3 findings each; every finding carries numeric evidence and a `source`, same contract as insights. Missing view, thin view, or evidence-free finding ⇒ FAIL.
- `player_notes[<team_key>:<player_name>]`: one note per reader for every carded player. Missing ⇒ FAIL.
- The audience layer is built last from the finished document and never adds data; a number that is missing drops its sentence.
- Missing is not zero on match day either: `live_half_analyzer` lists the stats the provider did not publish in `starters[].missing_stats`, and the live report leaves those cells empty instead of reading the placeholder 0.
- Expected values scale the magnitude (`long + |long| × (multiplier − 1)`), so an injury or fatigue reduction makes a negative value more negative rather than closer to zero.
- Both rows of the matchup table use `common.matchup_edge` (mean of attack created and defence conceded against the 1.32 baseline); the caption states the same rule.
- Reader text uses `src/core/glossary.py` only: no field names, status codes or English state names in the rendered report; missing values render as “—”. Number-to-word mappings (rating bands, strengths/weaknesses, favourite, core asset) follow `glossary.READING_RULES` and are printed in the report.
- `STATUS == FAIL` hides all three reader sections in the rendered report (rule: FAIL 禁止交付解读); data tables remain for debugging.
- Offline acceptance runs (`offline_fixture_acceptance=True`, veto ticked by `offline_acceptance_bot`) write to `outputs/acceptance/` and render as “离线验收样本”. They never share a path with `outputs/reports/` or `outputs/briefs/`; previously the test harness overwrote the production report with an APPROVED sample.

Known data-contract gaps surfaced to readers (flagged in the report, not fixed here):

- Match-day `progression_passes_p90` counts only passes into the final third and `possession_lost_p90` counts only dispossessions; the long-term values also include line-breaking passes and “possession lost”. The match snapshots do not publish those fields.
- `finishing_xgot_minus_xg` and `gk_goals_prevented` are window sums long-term but single-match values on match day; the two are not comparable cell to cell, and UpdatedLong adds the match value without dropping matches that left the window.
- Match-day pass accuracy, aerials (half-time only) and discipline exist in the snapshots but are not read by the report pipeline; the report says so in the remark column instead of claiming the data is absent.
- A stat the provider omits for a player is shown as “—” in both live and post, although many of these are provable zeros (no shot ⇒ xG 0). Proving them from the shot map is not implemented.
- Per-90 match values from very short appearances are printed with a warning below 30 minutes, not suppressed.
- `src/post_match_audit.py` (legacy appendix) still coerces missing xG/xA to 0 and names this fixture's players in code; the report renders its zeros as “—”.
- Radar context axes fall back to neutral values when unmeasured (`stability` 55 without CV, `load_health` 50 without a 14-day record); the report labels them as such.
- Rotation lists, 60-minute substitution warnings and Plan B/C from the agent rule's template item ④ are not generated by code.

## Portable runtime (chat sandboxes)

The report path (`report`, `scout`, `doctor`, `inventory`, `ingest`, `show`, `package`) imports the standard library only; the browser driver, database and HTTP clients are imported inside the data commands that need them. `tests/test_portable_package.py` runs these commands with `python -S`, so a new third-party import on the report path fails the suite.

- `package` zips the runtime, the sample inputs and `docs/chatgpt_execution_plan.md` with `MANIFEST.json`: a hash per file and a fingerprint of each sample report (the whole report document minus generation time and output paths).
- `doctor` fails when a program file differs from the manifest or when the sample reports built in the current environment do not match the fingerprints. It is the gate a chat model must pass before it may hand over any report.
- Data fetching does not travel: `sync` needs a browser session against the provider. New fixtures are prepared where the repository lives and uploaded; `ingest` recognises each file by content.

