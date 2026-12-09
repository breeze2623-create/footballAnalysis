# Football Quant Dual-Engine Agent（现代足球技战术与双引擎量化分析 Agent — V3.1 解说级分层架构版）

基于 **V2.1 只读数学内核** 与 **引擎 2.5 公开数据个体体能 ML 引擎**，本系统完成了 **独立日志 (`logs/`) + 分级可复用数据库 (`database/`) + 存储/采集/引擎/应用四层物理分离**（V3.0）及 **专业体育解说级赛前/赛后应用层（V3.1 `src/app/match_intel/`）** 升级，并通过 **AST 架构边界守护测试** 确保长期演进不腐化。

## 核心架构与特性

### 1. 四层物理分离架构（严格单向依赖）
- **独立日志中心（`logs/` + `src/common/logging_setup.py`）**：按 `app / engine / ingestion / storage` 分目录轮转归档 + `runs/*.jsonl` 单次执行审计，支持 `FOOTBALL_QUANT_LOG_DIR` 外部挂载；进度输出至 `stderr`，保障 `doctor`/`verify` 的 `stdout` 纯净 JSON。
- **可复用分级数据库中心（`database/` + `src/storage/` + `src/ingestion/`）**：支持 `FOOTBALL_QUANT_DATA_DIR` 外部挂载并兼容回退历史 `data/`：
  - `database/reference/`（L0 静态主数据，入 Git）：`stadiums.json`、`league_priors.json`，新增多球队零重复拷贝。
  - `database/raw/`（L1 Bronze 原始快照归档）：`fotmob/{leagues,teams,matches}/` 与 `transfermarkt/injuries/`，支持 `rebuild-db` 纯离线零浏览器重建 DuckDB。
  - `database/duckdb/`（L2 Silver 结构化 DuckDB）：`teams/<team_key>.duckdb`（按队隔离）、`corpus/<league>.duckdb`（跨队语料库）与 `opponents/opp_<id>.duckdb`（可复用对手近场库，支持赛前/赛后缺失自动补采）。
  - `database/features/`（L3 Gold 原生 Parquet 因果特征缓存）与 `database/models/`（L4 校准回测缓存）：内容指纹驱动自动失效，严格遵循零未来泄露。
  - `database/snapshots/pre_match/`（冻结赛前预测快照）：供赛后复盘精确核对赛前预测偏差，且不受 `cache --action clear` 清理影响。
- **引擎端（`src/engine/` — 纯量化/ML 内核，零 UI/爬虫依赖）**：
  - **V2.1 只读数学内核**（`src/engine/v21/engine1_talent.py` & `engine2_fatigue.py`，公式零改动、SHA-256 锁定）。
  - **引擎 2.5**（`src/engine/ml_readiness/` 8 个高内聚模块 + `src/engine/facade.py` 统一门面）：6 档战术位置代谢系数、年龄单调半衰期、地面/争顶解耦、Kalman/CUSUM、生理单调约束 Ridge & HistGBM、Walk-Forward 回测、单场无泄露体能审计。
- **应用端（`src/app/` — 专业体育解说级人·赛·技分析，零直接 SQL/爬虫依赖）**：
  - `src/app/match_intel/`（V3.1 专业解说智能模块）：
    - **赛前报告（`match --mode preview`）**：解说台 60 秒播报提要、焦点球员卡、**详细球员技术基线 + 预计首发/替补与个人本场预期**、**双向五维战术对位矩阵**（本地不足时自动补采对手近场库，支持 `--no-fetch-opponent`）、**确定性泊松 + Dixon-Coles 比分概率矩阵与三态赛况剧本推理**。
    - **赛后复盘（`match --mode review`）**：赛后含金量定性总览、**4–6 条深层 Insights**、**战术亮点/败笔 & 球员亮点/败笔**、**赛前分析 vs 赛后实况全维差异（优先核对赛前冻结快照）**、**严格零泄露球员实测 vs 期望偏差榜（Overperformers ↑ / Underperformers ↓ + 量化原因）**、本场五通道切片与关键事件轴、**重要数据更新账本**。
  - `src/app/radar/`（7 维技战术雷达、五通道、四线 9 维画像、赛前期望/赛后三态去噪建模）。
  - `src/app/rendering/`（统一 CSS 主题、进程级字体缓存、2D 防重叠排版、SVG/PNG/Markdown/单文件 HTML，新增 **赛前比分概率矩阵图** 与 **赛后球员预期偏差双向柱状图**）。
  - `src/app/services/` & `src/app/cli.py`（用例服务与轻量化 CLI；根目录 `src/*.py` 保留向后兼容薄垫片）。

### 2. 全主流 IDE / AI Agent 开箱兼容（Antigravity & Cursor 实测）
- 通用规范：`AGENTS.md`、`.cursor/rules/football-analyst.mdc`、`.agent/skills/football-analyst/SKILL.md`、`GEMINI.md`、`CLAUDE.md`、`.github/copilot-instructions.md`、`.windsurfrules`、`.clinerules`。
- 便携调用：`./scripts/run_agent.sh`（Linux/macOS）、`.\scripts\run_agent.ps1`（Windows）、`football-quant`（`pip install -e .`）。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
playwright install chromium

# 0. 五维全栈自检（日志 / 数据库 / 引擎 / 应用 / 多 IDE 规范）
./scripts/run_agent.sh doctor --team ac_milan

# 1. 增量同步 + 数据完整性闸门（修补字段映射后可直接用 rebuild-db 纯离线重建）
./scripts/run_agent.sh sync --team ac_milan --limit 15
./scripts/run_agent.sh verify --team ac_milan
./scripts/run_agent.sh rebuild-db --team ac_milan

# 2. 构建全联赛公开 ML 语料（供引擎 2.5 跨队泛化）
./scripts/run_agent.sh sync-corpus --team ac_milan --teams 20 --matches-per-team 30

# 3. 全景 MECE 报告 / 独立赛前预测 / 独立赛后复盘 / Walk-Forward 回测
./scripts/run_agent.sh analyze --team ac_milan
./scripts/run_agent.sh match --team ac_milan --mode preview
./scripts/run_agent.sh match --team ac_milan --mode review
./scripts/run_agent.sh backtest-fatigue --team ac_milan

# 4. L3/L4 衍生缓存管理与全量回归 + 架构边界测试
./scripts/run_agent.sh cache --action status
pytest -v
```
