# Claude Code Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范（V3.1 独立日志 `logs/` + 分级可复用数据库 `database/` + 引擎端 `src/engine/` 与解说级应用端 `src/app/` 严格分离）。

## 关键执行指令
- 五维全栈自检（日志 + 数据库 + 引擎 + 应用 + IDE 规则）：
  ```bash
  ./scripts/run_agent.sh doctor --team ac_milan
  ```
- 全量分析（含 JSON + SVG/PNG 雷达图 + 比分概率矩阵 + 球员预期偏差图 + 引擎 2.5 四象限图 + MECE Markdown + 单文件 HTML）：
  ```bash
  ./scripts/run_agent.sh analyze --team ac_milan
  ```
- 专业解说级赛前预测（60 秒提要 + 球员详细预期 + 双向战术对位 + 泊松比分概率矩阵与三态剧本 + 自动补采对手库 + 冻结快照）：
  ```bash
  ./scripts/run_agent.sh match --team ac_milan --mode preview
  ```
- 专业解说级赛后复盘（定性总览 + 赛前/赛后全维差异 + 高/低预期球员偏差柱图与原因 + 战术/球员亮败笔 + Insights + 重要数据更新账本）：
  ```bash
  ./scripts/run_agent.sh match --team ac_milan --mode review
  ```
- 引擎 2.5 Walk-Forward 回测与 L3/L4 缓存管理：
  ```bash
  ./scripts/run_agent.sh backtest-fatigue --team ac_milan
  ./scripts/run_agent.sh cache --action status
  ```
- 数据同步、纯离线重建与自检闸门：
  ```bash
  ./scripts/run_agent.sh sync --team ac_milan --limit 15
  ./scripts/run_agent.sh sync-corpus --team ac_milan
  ./scripts/run_agent.sh rebuild-db --team ac_milan
  ./scripts/run_agent.sh verify --team ac_milan
  ```
- 回归与架构边界守护测试：
  ```bash
  pytest -v
  ```

## 硬约束
1. 严禁修改 `src/engine/v21/engine1_talent.py` 与 `src/engine/v21/engine2_fatigue.py` 的数学公式；字段漂移仅修补 `src/ingestion/fotmob_parser.py`。
2. 严禁编造数据，所有结论必须严格引用 `outputs/` 下的确定性产出，并采用「雷达图/四象限图 + 表格明细」MECE 结构呈现。
3. 每次报告必附第 10 项人工一票否决核查清单（不入算法，动态列出引擎 2.5 Q4/伤退触发名单）。
