---
name: football-analyst
description: 现代足球技战术与双引擎量化分析技能（FotMob单源 + TM伤病 + DuckDB）。用于球队四线体检、五通道诊断、赛前期望雷达预测、赛后实际值+修正值复盘以及体能红黄灯轮换。
---

# Football Analyst Skill

## 适用触发场景
- 用户要求分析指定球队（默认 `ac_milan` AC 米兰）近期技战术、攻防漏斗、五通道优劣或四线球员画像。
- 用户要求对下轮或指定对手进行**赛前分析**（必须给出雷达图展示的**本场期望值**）。
- 用户要求对刚结束或指定 `match_id` 比赛进行**赛后复盘**（必须给出雷达图展示的**本场实际值 + 赛后修正值**）。
- 用户要求评估体能疲劳红黄灯、轮换名单、60 分钟保护性换人或 Plan B/C 预案。

## 标准执行步骤
1. **同步与自检（需更新数据时）**：
   ```bash
   ./scripts/run_agent.sh sync --team ac_milan --limit 15
   ./scripts/run_agent.sh verify --team ac_milan
   ```
   - 若 `verify` 输出 `STATUS: NEEDS_FIELD_PATCH`，立即查看 `data/raw/match_*.json` 与 `data/raw/league_*.json`，**仅修补 `src/fetcher_fotmob.py` 映射**，严禁更改 `src/engine1_talent.py` 与 `src/engine2_fatigue.py` 公式。
2. **双引擎分析与 MECE 雷达产物生成**：
   - 全量全景报告：`./scripts/run_agent.sh analyze --team ac_milan`
   - 专项赛前分析（本场期望值）：`./scripts/run_agent.sh match --team ac_milan --mode preview [--opponent "<对手>" --away]`
   - 专项赛后复盘（本场实际值 + 赛后修正值）：`./scripts/run_agent.sh match --team ac_milan --mode review [--match-id <ID>]`
3. **输出交付规范（MECE 零信息丢失）**：
   - 严格基于 `outputs/<team>_report.json`（及相关 match JSON）回答，禁止心算或编造数据。
   - 交付内容必须包含**雷达图展示**（引用 `outputs/charts/*.svg` / `*.png` 或 `outputs/<team>_report.html`）+ **完整表格明细**（不得仅输出表格）。
   - 必附**第 10 项人工一票否决核查清单**（更衣室关系、合同心态、主帅信任度、隐性伤病，严禁入模）。
4. **回归校验（代码修改后必跑）**：
   ```bash
   pytest -v
   ```
