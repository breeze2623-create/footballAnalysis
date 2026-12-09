---
name: football-analyst
description: 现代足球技战术与双引擎+引擎2.5 ML体能量化分析技能（V3.0 分层架构：独立日志 + 分级可复用数据库 + 引擎/应用分离）。用于球队四线体检、五通道诊断、赛前期望雷达预测、赛后实际值+修正值复盘、引擎2.5个体体能四象限评估及Walk-Forward回测。
---

# Football Analyst Skill

## 适用触发场景
- 用户要求分析指定球队（默认 `ac_milan` AC 米兰）近期技战术、攻防漏斗、五通道优劣或四线球员画像。
- 用户要求对下轮或指定对手进行**赛前分析**（必须给出雷达图展示的**本场期望值**，并融合 V2.1 宏观 + 引擎 2.5 个体正交体能乘数）。
- 用户要求对刚结束或指定 `match_id` 比赛进行**赛后复盘**（必须给出雷达图展示的**本场实际值 + 赛后修正值**及**单场球员体能迁移审计**）。
- 用户要求评估个体体能就绪度、运动机能衰减（对抗/跑动代理下滑）、门将低折损评估、轮换名单、60 分钟保护性换人或 Walk-Forward 回测。

## 标准执行步骤
1. **五维自检与数据同步（按需执行）**：
   ```bash
   ./scripts/run_agent.sh doctor --team ac_milan
   ./scripts/run_agent.sh sync --team ac_milan --limit 15
   ./scripts/run_agent.sh verify --team ac_milan
   # 如需纯离线从 database/raw/ 重建 DuckDB 或刷新全联赛公开 ML 语料：
   ./scripts/run_agent.sh rebuild-db --team ac_milan
   ./scripts/run_agent.sh sync-corpus --team ac_milan
   ```
   - 若 `verify` 输出 `STATUS: NEEDS_FIELD_PATCH`，立即查看 `database/raw/fotmob/` 原始 JSON，**仅修补 `src/ingestion/fotmob_parser.py` 映射**，严禁更改 `src/engine/v21/engine1_talent.py` 与 `src/engine/v21/engine2_fatigue.py` 公式。
2. **双引擎 + 引擎 2.5 分析与 MECE 应用产物生成**：
   - 全量全景报告（JSON + MD + HTML + 雷达图 + 专项解说图 + 四象限图）：`./scripts/run_agent.sh analyze --team ac_milan`
   - 专业解说级赛前预测（60秒提要 + 球员详细预期 + 双向战术 + 泊松比分概率矩阵图与剧本 + 自动补采对手库 + 冻结快照）：`./scripts/run_agent.sh match --team ac_milan --mode preview [--opponent "<对手>" --away --no-fetch-opponent]`
   - 专业解说级赛后复盘（定性总览 + 赛前/赛后差异 + 球员预期偏差柱图与高/低预期原因 + 战术/球员亮败笔 + Insights + 数据更新账本）：`./scripts/run_agent.sh match --team ac_milan --mode review [--match-id <ID> --no-fetch-opponent]`
   - 引擎 2.5 Walk-Forward 回测与衍生缓存管理：`./scripts/run_agent.sh backtest-fatigue --team ac_milan` / `./scripts/run_agent.sh cache --action status`
3. **输出交付规范（MECE 零信息丢失）**：
   - 严格基于 `outputs/<team>_report.json`（及相关 match / backtest JSON）回答，禁止心算或编造数据。
   - 交付内容必须包含**雷达图 + 引擎 2.5 四象限图**（引用 `outputs/charts/*.svg` / `*.png` 或 `outputs/*.html`）+ **完整表格明细**（不得仅输出表格）。
   - 必附**第 10 项人工一票否决核查清单**（严禁入模，动态突出 Q4 非赛程滑坡与上场伤退球员）。
4. **回归与架构边界校验（代码修改后必跑）**：
   ```bash
   pytest -v
   ```
