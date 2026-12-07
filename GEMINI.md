# Gemini / Antigravity Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范。

## 快捷工作流
1. 同步并校验数据：`./scripts/run_agent.sh sync --team ac_milan --limit 15 && ./scripts/run_agent.sh verify --team ac_milan`
2. 生成全景报告（雷达图 + 明细表）：`./scripts/run_agent.sh analyze --team ac_milan`
3. 赛前预测（本场期望值雷达）：`./scripts/run_agent.sh match --team ac_milan --mode preview`
4. 赛后复盘（本场实际值 + 赛后修正值雷达）：`./scripts/run_agent.sh match --team ac_milan --mode review`
5. 回归验证：`pytest -v`

## 硬约束
- 不改动 `src/engine1_talent.py` 和 `src/engine2_fatigue.py` 的数学公式。
- 输出严格遵循 MECE 原则，包含雷达图展示与完整表格明细，不丢失任何 V2.1 指标，并附第 10 项人工尽调清单。
