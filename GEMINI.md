# Gemini / Antigravity Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范（V3.2 锁定架构：独立日志 `logs/` + 分级可复用数据库 `database/` + 中立契约 `src/contracts/` + 三引擎 `src/engine/`（含引擎 3 战术引擎 `src/engine/tactical/`）与解说级赛前/赛后应用端 `src/app/` 严格分离）。

## 快捷工作流
1. 一键五维全栈自检：`./scripts/run_agent.sh doctor --team ac_milan`
2. 同步并校验数据：`./scripts/run_agent.sh sync --team ac_milan --limit 15 && ./scripts/run_agent.sh verify --team ac_milan`
3. 纯离线从 `database/raw/` 重建库（字段修补后秒级重刷）：`./scripts/run_agent.sh rebuild-db --team ac_milan`
4. 同步全联赛 20 队公开在线语料（供引擎 2.5 与引擎 3 在线训练与回测）：`./scripts/run_agent.sh sync-corpus --team ac_milan`
5. 生成全景报告（雷达图 + 比分矩阵 + 15分钟节奏 + 球员偏差图 + 引擎 2.5 四象限图 + 明细表 + HTML）：`./scripts/run_agent.sh analyze --team ac_milan`
6. 专业解说级赛前预测（60秒提要 + 球员详细预期 + 双向主帅与多线环境 + 比分概率/三态剧本/15m节奏/What-If 融合 + 自动补采对手库 + 冻结快照）：`./scripts/run_agent.sh match --team ac_milan --mode preview [--formation 4-3-3 --rest-players "Name"]`
7. 专业解说级赛后复盘（定性总览 + 赛前/赛后差异 + 高/低预期球员归因 + 双方主帅临场指挥复盘 + 赛后体能变化 + Insights + 重要数据更新账本）：`./scripts/run_agent.sh match --team ac_milan --mode review [--match-id <ID>]`
8. 引擎 2.5 & 引擎 3 在线语料 Walk-Forward 回测与衍生缓存管理：`./scripts/run_agent.sh backtest-fatigue --team ac_milan` / `./scripts/run_agent.sh backtest-tactical --team ac_milan` / `./scripts/run_agent.sh cache --action status`
9. 回归与架构边界验证：`pytest -v`

## 硬约束
- 不改动 `src/engine/v21/engine1_talent.py` 和 `src/engine/v21/engine2_fatigue.py` 的数学公式；字段漂移仅修补 `src/ingestion/fotmob_parser.py`。
- 引擎 2.5（`src/engine/ml_readiness/`）与引擎 3（`src/engine/tactical/`）100% 基于公开连贯 FotMob 数据，严禁将第 10 项人工尽调信号写入算法，应用端仅通过 `src/engine/facade.py` 消费引擎输出。
- 输出严格遵循 MECE 原则，去 AI 味专业中文解说风格，包含雷达图/四象限图/15m节奏图/专项解说图与完整表格明细，不丢失任何 V2.1 指标，并动态附带第 10 项人工尽调清单。
