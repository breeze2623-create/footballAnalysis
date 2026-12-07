# Claude Code Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范。

## 关键执行指令
- 全量分析（含 JSON + SVG/PNG 雷达图 + MECE Markdown + 单文件 HTML）：
  ```bash
  ./scripts/run_agent.sh analyze --team ac_milan
  ```
- 赛前分析（雷达图展示**本场期望值**）：
  ```bash
  ./scripts/run_agent.sh match --team ac_milan --mode preview
  ```
- 赛后复盘（雷达图展示**本场实际值 + 赛后修正值**）：
  ```bash
  ./scripts/run_agent.sh match --team ac_milan --mode review
  ```
- 数据同步与自检闸门：
  ```bash
  ./scripts/run_agent.sh sync --team ac_milan --limit 15
  ./scripts/run_agent.sh verify --team ac_milan
  ```
- 回归测试：
  ```bash
  pytest -v
  ```

## 硬约束
1. 严禁修改 `src/engine1_talent.py` 与 `src/engine2_fatigue.py` 的数学公式。
2. 严禁编造数据，所有结论必须严格引用 `outputs/` 下的确定性产出，并采用「雷达图 + 表格明细」MECE 结构呈现。
3. 每次报告必附第 10 项人工一票否决核查清单（不入算法）。
