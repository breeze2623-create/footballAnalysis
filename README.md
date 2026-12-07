# footballAnalysis

Framework-first 足球量化分析：双引擎（能力 / 负荷）产出长期画像，球探查询与赛前/赛中/赛后简报共用同一套 `MetricCard` 四态（`long / expected / actual / updated_long`）。战术剧本与 Dixon-Coles/MC 概率仅作附录。

## 快速开始

```bash
python -m pip install -r requirements.txt
# 刷新球队报告（需要网络与 Playwright）
python -m src.cli sync --team ac_milan --limit 15
python -m src.cli analyze --team ac_milan
```

仓库已带离线验收夹具：`outputs/*_report.json`、米兰 vs 帕尔马 HT/FT/audit。

## Framework 入口（优先）

```bash
# 球探
python -m src.cli scout --mode player --player "Adrien Rabiot" --team ac_milan --vs parma
python -m src.cli scout --mode compare --player "Adrien Rabiot" --player "Ardon Jashari"
python -m src.cli scout --mode rank --team ac_milan --line MID --by progression_passes_p90
python -m src.cli scout --mode gaps --home ac_milan --away parma

# 简报
python -m src.cli brief --phase pre  --home ac_milan --away parma
python -m src.cli brief --phase live --home ac_milan --away parma \
  --snapshot outputs/ac_milan_vs_parma_ht_20261206.json
python -m src.cli brief --phase post --home ac_milan --away parma \
  --snapshot data/raw/match_5749770_ft.json \
  --audit outputs/ac_milan_vs_parma_audit_20261206.json
```

产物：`outputs/scout/`、`outputs/briefs/`。解读顺序固定为 **Long → Expected → Actual 偏离 → updated_long**；赛中 Actual 视为 provisional。

## 硬验收闸门（长程自检）

```bash
python -m src.cli simulate          # A/B 场景 + C1 plan_checklist + D1 human-accept
python -m src.cli accept            # 真人级硬验收（含对抗 integrity）
python -m src.cli strict-accept     # 对抗+真人+simulate 代码硬验收 harness
python -m src.sim.plan_checklist
```

覆盖：
- 球探 A1–A4
- 赛事 B1–B3 + 口径一致 B4
- 定稿 C1 `plan_checklist`（文件面、雷达轴、简报章节、人工否决、假 0 分拦截、伤病 Expected 收缩等）
- 真人级 D1 `tests/test_human_accept_milan_parma.py`（雷达可用性、provisional、四态、口径、Moreira 半场噪声回归）
- 对抗 D0 `tests/test_adversarial_integrity.py`（空 brief / 无 Actual / 无 provisional / 假 0 分不得 false-green）

`STATUS` 必须为 `PASS`（`fail_count>0` 即失败；`NEEDS_REVIEW` 仅在无 FAIL 时允许；`APPROVED` 仅当 `STATUS==PASS`）。样例：`outputs/briefs/scenario_validate_ac_milan_vs_parma.json`、`outputs/briefs/plan_checklist_ac_milan_vs_parma.json`、`outputs/briefs/strict_acceptance_harness_ac_milan_vs_parma.json`。

```bash
python -m pytest -q
```

## 架构分层

| 层 | 路径 | 职责 |
|---|---|---|
| L0–L1 | `src/engine1_talent.py`, `src/engine2_fatigue.py`, `src/fetcher_*` | 数据与冻结公式 |
| L2 框架核 | `src/core/` | MetricCard / expectancy / radar / insights / crosscheck / validate |
| L3 球探 | `src/scout/query.py` | player / compare / rank / gaps |
| L4 简报 | `src/briefing/` | pre / live / post |
| L5 验收 | `src/sim/scenario_validate.py` | Milan–Parma 端到端门禁 |

遗留 `live_half_analyzer` / `post_match_audit` / `matchup_sim` 保留作深度附录；默认用户路径走 `brief` / `scout`。

## Agent 规则

见 `.cursor/rules/football-analyst.mdc`：禁止心算编数、洞察须带 evidence、`FAIL` 禁止交付解读。
