---
name: football-analyst
description: 现代足球技战术与双引擎+引擎2.5 ML体能量化分析技能（FotMob单源 + TM伤病 + DuckDB）。用于球队四线体检、五通道诊断、赛前期望雷达预测、赛后实际值+修正值复盘、引擎2.5个体体能四象限评估及Walk-Forward回测。
---

# Football Analyst Skill

## 适用触发场景
- 用户要求分析指定球队（默认 `ac_milan` AC 米兰）近期技战术、攻防漏斗、五通道优劣或四线球员画像。
- 用户要求对下轮或指定对手进行**赛前分析**（必须给出雷达图展示的**本场期望值**，并融合 V2.1 宏观 + 引擎 2.5 个体正交体能乘数）。
- 用户要求对刚结束或指定 `match_id` 比赛进行**赛后复盘**（必须给出雷达图展示的**本场实际值 + 赛后修正值**及**单场球员体能迁移审计**）。
- 用户要求评估个体体能就绪度、运动机能衰减（对抗/跑动代理下滑）、门将低折损评估、轮换名单、60 分钟保护性换人或 Walk-Forward 回测。

## 标准执行步骤
1. **全栈自检与数据同步（按需执行）**：
   ```bash
   ./scripts/run_agent.sh doctor --team ac_milan
   ./scripts/run_agent.sh sync --team ac_milan --limit 15
   ./scripts/run_agent.sh verify --team ac_milan
   # 如需构建/刷新全联赛公开 ML 训练语料（供引擎 2.5 跨队泛化）：
   ./scripts/run_agent.sh sync-corpus --team ac_milan
   ```
   - 若 `verify` 输出 `STATUS: NEEDS_FIELD_PATCH`，立即查看 `data/raw/match_*.json` 与 `data/raw/league_*.json`，**仅修补 `src/fetcher_fotmob.py` 映射**，严禁更改 `src/engine1_talent.py` 与 `src/engine2_fatigue.py` 公式。
2. **双引擎 + 引擎 2.5 分析与 MECE 应用产物生成**：
   - 全量全景报告（JSON + MD + HTML + 雷达图 + 四象限图）：`./scripts/run_agent.sh analyze --team ac_milan`
   - 独立赛前简报（JSON + MD + HTML + 期望雷达 + 四象限图）：`./scripts/run_agent.sh match --team ac_milan --mode preview [--opponent "<对手>" --away]`
   - 独立赛后复盘（JSON + MD + HTML + 三态雷达 + 体能审计）：`./scripts/run_agent.sh match --team ac_milan --mode review [--match-id <ID>]`
   - 引擎 2.5 Walk-Forward 回测与重点球员盲测回放：`./scripts/run_agent.sh backtest-fatigue --team ac_milan`
3. **输出交付规范（MECE 零信息丢失）**：
   - 严格基于 `outputs/<team>_report.json`（及相关 match / backtest JSON）回答，禁止心算或编造数据。
   - 交付内容必须包含**雷达图 + 引擎 2.5 四象限图**（引用 `outputs/charts/*.svg` / `*.png` 或 `outputs/*.html`）+ **完整表格明细**（不得仅输出表格）。
   - 必附**第 10 项人工一票否决核查清单**（严禁入模，动态突出 Q4 非赛程滑坡与上场伤退球员）。
4. **回归校验（代码修改后必跑）**：
   ```bash
   pytest -v
   ```
