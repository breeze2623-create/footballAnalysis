# Gemini / Antigravity Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范（引擎层 vs 应用层严格分离）。

## 快捷工作流
1. 一键全栈环境与规则自检：`./scripts/run_agent.sh doctor --team ac_milan`
2. 同步并校验数据：`./scripts/run_agent.sh sync --team ac_milan --limit 15 && ./scripts/run_agent.sh verify --team ac_milan`
3. 同步全联赛公开 ML 语料（可选，供引擎 2.5 跨队训练）：`./scripts/run_agent.sh sync-corpus --team ac_milan`
4. 生成全景报告（雷达图 + 引擎 2.5 四象限图 + 明细表 + HTML）：`./scripts/run_agent.sh analyze --team ac_milan`
5. 独立赛前简报（本场期望值雷达 + V2.1/引擎 2.5 正交体能乘数 + 轮换）：`./scripts/run_agent.sh match --team ac_milan --mode preview`
6. 独立赛后复盘（实际值 + 赛后修正值雷达 + 单场球员体能迁移审计）：`./scripts/run_agent.sh match --team ac_milan --mode review`
7. 引擎 2.5 Walk-Forward 回测报告：`./scripts/run_agent.sh backtest-fatigue --team ac_milan`
8. 回归验证：`pytest -v`

## 硬约束
- 不改动 `src/engine1_talent.py` 和 `src/engine2_fatigue.py` 的数学公式。
- 引擎 2.5（`src/engine2_ml_readiness.py`）100% 基于公开连贯 FotMob 数据，严禁将第 10 项人工尽调信号写入算法。
- 输出严格遵循 MECE 原则，包含雷达图/四象限图与完整表格明细，不丢失任何 V2.1 指标，并动态附带第 10 项人工尽调清单。
