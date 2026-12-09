# Gemini / Antigravity Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范（V3.1 独立日志 `logs/` + 分级可复用数据库 `database/` + 引擎端 `src/engine/` 与解说级应用端 `src/app/` 严格分离）。

## 快捷工作流
1. 一键五维全栈自检：`./scripts/run_agent.sh doctor --team ac_milan`
2. 同步并校验数据：`./scripts/run_agent.sh sync --team ac_milan --limit 15 && ./scripts/run_agent.sh verify --team ac_milan`
3. 纯离线从 `database/raw/` 重建库（字段修补后秒级重刷）：`./scripts/run_agent.sh rebuild-db --team ac_milan`
4. 同步全联赛公开 ML 语料（可选，供引擎 2.5 跨队训练）：`./scripts/run_agent.sh sync-corpus --team ac_milan`
5. 生成全景报告（雷达图 + 比分矩阵 + 球员偏差图 + 引擎 2.5 四象限图 + 明细表 + HTML）：`./scripts/run_agent.sh analyze --team ac_milan`
6. 专业解说级赛前预测（60秒提要 + 球员详细预期 + 双向战术 + 比分概率与三态剧本 + 自动补采对手库 + 冻结快照）：`./scripts/run_agent.sh match --team ac_milan --mode preview`
7. 专业解说级赛后复盘（定性总览 + 赛前/赛后差异 + 高/低预期球员与原因 + 战术/球员亮败笔 + Insights + 重要数据更新账本）：`./scripts/run_agent.sh match --team ac_milan --mode review`
8. 引擎 2.5 Walk-Forward 回测与衍生缓存管理：`./scripts/run_agent.sh backtest-fatigue --team ac_milan` / `./scripts/run_agent.sh cache --action status`
9. 回归与架构边界验证：`pytest -v`

## 硬约束
- 不改动 `src/engine/v21/engine1_talent.py` 和 `src/engine/v21/engine2_fatigue.py` 的数学公式；字段漂移仅修补 `src/ingestion/fotmob_parser.py`。
- 引擎 2.5（`src/engine/ml_readiness/`）100% 基于公开连贯 FotMob 数据，严禁将第 10 项人工尽调信号写入算法。
- 输出严格遵循 MECE 原则，包含雷达图/四象限图/专项解说图与完整表格明细，不丢失任何 V2.1 指标，并动态附带第 10 项人工尽调清单。
