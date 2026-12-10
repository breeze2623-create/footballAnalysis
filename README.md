# Football Quant Dual-Engine Agent（现代足球技战术与三引擎量化分析 Agent — V3.2 锁定架构与战术引擎版）

基于 **V2.1 只读数学内核**、**引擎 2.5 个体体能 ML 引擎** 与 **引擎 3 教练·交叉博弈·多线环境战术引擎（V3.2）**，本系统完成了 **独立日志 (`logs/`) + 分级可复用数据库 (`database/`) + 中立契约 (`src/contracts/`) + 引擎端 (`src/engine/`) + 解说级赛前/赛后应用端 (`src/app/`)** 的物理分层与无环三阶段协同架构，并通过 **AST 架构边界 + SHA-256 只读锁测试** 保障长期迭代不腐化。

## 核心架构与特性

### 1. 锁定四层物理分离 + 契约防腐架构（严格单向依赖）
- **独立日志中心（`logs/` + `src/common/logging_setup.py`）**：按 `app / engine / ingestion / storage` 分目录轮转归档 + `runs/*.jsonl` 单次执行审计，支持 `FOOTBALL_QUANT_LOG_DIR` 外部挂载；进度输出至 `stderr`，保障 `doctor`/`verify` 的 `stdout` 纯净 JSON。
- **可复用分级数据库中心（`database/` + `src/storage/` + `src/ingestion/`）**：支持 `FOOTBALL_QUANT_DATA_DIR` 外部挂载并兼容回退历史 `data/`：
  - `database/reference/`（L0 静态主数据，入 Git）：`stadiums.json`、`league_priors.json`，新增多球队零重复拷贝。
  - `database/raw/`（L1 Bronze 原始快照归档）：`fotmob/{leagues,teams,matches}/` 与 `transfermarkt/injuries/`，支持 `rebuild-db` 纯离线零浏览器重建 DuckDB。
  - `database/duckdb/`（L2 Silver 结构化 DuckDB）：`teams/<team_key>.duckdb`（按队隔离）、`corpus/<league>.duckdb`（20 队全联赛在线语料库）与 `opponents/opp_<id>.duckdb`（可复用对手近场与主帅战术库，支持赛前/赛后缺失自动联网补采）。
  - `database/features/`（L3 Gold 原生 Parquet 因果特征缓存）与 `database/models/`（L4 校准回测缓存）：内容指纹驱动自动失效，严格遵循零未来泄露。
  - `database/snapshots/pre_match/`（冻结赛前预测快照）：具备防开球后回填门禁，供赛后复盘精确核对赛前预测偏差，不受 `cache --action clear` 影响。
- **中立契约与三引擎协同内核（`src/contracts/` + `src/engine/` — 零 UI/爬虫/裸 SQL 依赖）**：
  - **契约与三阶段无环编排**：`src/contracts/engine_protocol.py` + `src/engine/registry.py` + `src/engine/coordinator.py` + 唯一公开门面 `src/engine/facade.py`（正交 `FactorContribution` 因子总线 + 能力标记自动发现）。
  - **V2.1 只读数学内核**（`src/engine/v21/engine1_talent.py` & `engine2_fatigue.py`，公式零改动、SHA-256 锁定）。
  - **引擎 2.5**（`src/engine/ml_readiness/` 8 个高内聚模块）：6 档战术位置代谢系数、年龄单调半衰期、地面/争顶解耦、Kalman/CUSUM、生理单调约束 Ridge & HistGBM、在线全联赛语料 Walk-Forward 回测、单场无泄露体能审计。
  - **引擎 3 战术引擎**（`src/engine/tactical/` + `src/engine/simulation/`）：教练战术画像（阵型、风格、15 分钟攻防节奏、半场走廊调整、换人习惯与信任替补、“让谁干什么”角色部署、停赛代理教练免疫）、双向对手×教练 1D EB 残差交叉博弈（零重复计数 + 门将兜底 + PPDA 失误传导 + 自动 What-If）、多线赛程与积分环境因子（欧战/联赛夹心赛程与实测杯赛轮换校准）、赛后临场指挥偏离审计与 Walk-Forward 战术回测。
- **应用端（`src/app/` — 收口至赛前报告与赛后复盘，零直接 SQL/爬虫/引擎内部导入）**：
  - `src/app/match_intel/`：
    - **赛前报告（`match --mode preview`）**：解说台 60 秒播报提要、焦点球员卡、**详细球员技术基线 + 预计首发/替补与个人本场预期**、**双向五维战术对位 + 双方主帅画像与多线环境研判**（缺失对手库时自动联网补采）、**泊松 + Dixon-Coles 比分概率矩阵 + 15 分钟节奏图与 46'/60'/75' 换人节点 + What-If 战术/轮换情景推演**（支持 `--formation`、`--rest-players`）。
    - **赛后复盘（`match --mode review`）**：赛后含金量定性总览、**4–6 条深层 Insights**、**战术与球员亮点/败笔**、**赛前分析 vs 赛后实况全维差异（优先核对赛前冻结快照）**、**严格零泄露球员实测 vs 期望偏差榜与足球归因**、**双方主帅临场指挥与半场走廊转移复盘**、**赛后体能迁移图与明细**、**重要数据更新账本**。
  - `src/app/radar/`、`src/app/rendering/`（去 AI 味专业中文渲染、SVG/PNG/Markdown/单文件 HTML）、`src/app/services/` & `src/app/cli.py`。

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

# 0. 五维全栈自检（日志 / 数据库 / 引擎注册表 / 应用 / 多 IDE 规范）
./scripts/run_agent.sh doctor --team ac_milan

# 1. 增量同步 + 数据完整性闸门（修补字段映射后可直接用 rebuild-db 纯离线重建）
./scripts/run_agent.sh sync --team ac_milan --limit 15
./scripts/run_agent.sh verify --team ac_milan
./scripts/run_agent.sh rebuild-db --team ac_milan

# 2. 构建全联赛 20 队在线语料（供引擎 2.5 与引擎 3 在线训练及 Walk-Forward 回测）
./scripts/run_agent.sh sync-corpus --team ac_milan --teams 20 --matches-per-team 20

# 3. 全景报告 / 专业赛前前瞻（含 What-If & 15m 节奏） / 赛后复盘 / 双引擎在线回测
./scripts/run_agent.sh analyze --team ac_milan
./scripts/run_agent.sh match --team ac_milan --mode preview
./scripts/run_agent.sh match --team ac_milan --mode preview --opponent Parma --formation 4-3-3 --rest-players "Rafael Leao"
./scripts/run_agent.sh match --team ac_milan --mode review --match-id 5749770
./scripts/run_agent.sh backtest-fatigue --team ac_milan
./scripts/run_agent.sh backtest-tactical --team ac_milan

# 4. L3/L4 衍生缓存管理与全量回归 + 架构边界测试
./scripts/run_agent.sh cache --action status
pytest -v
```
