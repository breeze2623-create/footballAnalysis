# Claude Code Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范（引擎层 vs 应用层严格分离）。

## 关键执行指令
- 全栈自检（引擎 + 语料 + 应用 + IDE 规则）：
  ```bash
  ./scripts/run_agent.sh doctor --team ac_milan
  ```
- 全量分析（含 JSON + SVG/PNG 雷达图 + 引擎 2.5 四象限图 + MECE Markdown + 单文件 HTML）：
  ```bash
  ./scripts/run_agent.sh analyze --team ac_milan
  ```
- 独立赛前简报（雷达图展示**本场期望值**，融合 V2.1 宏观 + 引擎 2.5 正交体能乘数，输出 `.json/.md/.html`）：
  ```bash
  ./scripts/run_agent.sh match --team ac_milan --mode preview
  ```
- 独立赛后复盘（雷达图展示**本场实际值 + 赛后修正值** + 单场球员体能迁移审计，输出 `.json/.md/.html`）：
  ```bash
  ./scripts/run_agent.sh match --team ac_milan --mode review
  ```
- 引擎 2.5 Walk-Forward 回测：
  ```bash
  ./scripts/run_agent.sh backtest-fatigue --team ac_milan
  ```
- 数据同步与自检闸门：
  ```bash
  ./scripts/run_agent.sh sync --team ac_milan --limit 15
  ./scripts/run_agent.sh sync-corpus --team ac_milan
  ./scripts/run_agent.sh verify --team ac_milan
  ```
- 回归测试：
  ```bash
  pytest -v
  ```

## 硬约束
1. 严禁修改 `src/engine1_talent.py` 与 `src/engine2_fatigue.py` 的数学公式。
2. 严禁编造数据，所有结论必须严格引用 `outputs/` 下的确定性产出，并采用「雷达图/四象限图 + 表格明细」MECE 结构呈现。
3. 每次报告必附第 10 项人工一票否决核查清单（不入算法，动态列出引擎 2.5 Q4/伤退触发名单）。
