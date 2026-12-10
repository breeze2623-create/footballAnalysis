# Football Quant Multi-Engine Agent（现代足球技战术与四引擎自进化量化平台 — V5.0 声明式零遗漏架构版）

基于 **V2.1 只读数学内核**、**引擎 2.5 个体体能 ML 引擎（Mundlak CRE）**、**引擎 3.5 自适应 2D 阵容推演·多源伤停·交叉博弈与多线环境战术引擎** 与 **引擎 4 Optuna 严因果嵌套 CV 参数优化与特征消融引擎（V5.0）**，本系统践行 **「锁定脚手架与管道护栏、开放声明式数据目标（`run-intent`）」**，完成了 **独立日志 (`logs/`) + 分级长期可复用历史数据湖 (`database/`) + 中立不可变契约 (`src/contracts/`) + 四引擎无环协同内核 (`src/engine/`) + 解说级赛前/赛后应用端与 `LIVE_STRICT` 自治验收控制面 (`src/app/`)** 的物理分层，并通过 **AST 架构边界 + SHA-256 只读锁 + V5.0 契约兼容性防火墙（L0/L1/L2）+ 四维独立验收（含 10 项完整性硬门禁）** 保障长期安全自进化。

## 核心架构与特性

### 1. 锁定四层物理分离 + 开放声明式数据目标 + 自进化控制面（严格单向依赖）
- **独立日志中心（`logs/` + `src/common/logging_setup.py`）**：按 `app / engine / ingestion / storage` 分目录轮转归档 + `runs/*.jsonl` 单次执行审计，支持 `FOOTBALL_QUANT_LOG_DIR` 外部挂载；进度输出至 `stderr`，保障所有命令 `stdout` 纯净 JSON。
- **可复用分级数据库与长期历史湖（`database/` + `src/storage/` + `src/ingestion/`）**：支持 `FOOTBALL_QUANT_DATA_DIR` 外部挂载并兼容回退历史 `data/`：
  - `database/reference/`（L0 静态主数据与版本化参数包，入 Git）：`stadiums.json`、`league_priors.json` 与 **`params/`**（不可变 `ParamPack` + `active_manifest.json`，四级覆盖继承：`代码默认 → 全局包 → 联赛包 → 球队微调`）。
  - `database/raw/`（L1 Bronze 原始快照归档）：`fotmob/{leagues,teams,matches,standings_history}/` 与 `transfermarkt/injuries/`，支持 `rebuild-db --all` 纯离线零浏览器全量重建单队/对手/语料/长期湖。
  - `database/duckdb/`（L2 Silver 结构化 DuckDB）：
    - **`master/historical_lake.duckdb`**（V5.0 长期可复用主历史湖，供引擎 4 与全部业务引擎跨联赛跨赛季共享）：全粒度单场/球员/射门/战术元数据、**主数据实体表（`dim_{players,coaches,teams,competitions}_master`）**、**多源伤停真相（`fact_squad_availability`）**、**半场动量（`fact_match_half_stats`）**、**裁判与场地（`fact_match_referee_venue`）**、**主客状态切分（`fact_team_league_splits`）**、**转会摘要（`fact_team_transfers_summary`）**、**赛前赔率基准（`fact_match_pre_odds`）**、**教练执教履历（`fact_coach_tenure_history`）**、**历史积分榜（`fact_standings_history`）** 与 **幂等入湖台账（`meta_ingestion_registry`）**，支持 `acquisition_planner.py` 缺口驱动按需补采与零重复爬取复用。
    - `teams/<team_key>.duckdb`（按队隔离，支持任意俱乐部动态解析 `resolve_or_build_team_config`）、`corpus/<league>.duckdb` 与 `opponents/opp_<id>.duckdb`（可复用对手近场、伤停与主帅战术库）。
  - `database/features/`（L3 Gold 原生 Parquet 因果特征缓存 + **`training_sets/`** 长期因果训练面板）与 `database/models/`（L4 校准回测与确定性 Engine 1 制品缓存 + **`experiments/optuna_studies.db`** 持久化可断点续训 Optuna Study 库）。
  - `database/snapshots/pre_match/`（冻结赛前预测快照）：具备防开球后回填门禁，供赛后复盘精确核对赛前预测偏差，不受 `cache --action clear` 影响。
- **中立契约与四引擎协同内核（`src/contracts/` + `src/engine/` — 零 UI/爬虫/裸 SQL/子进程依赖）**：
  - **契约与三阶段无环编排**：`src/contracts/{engine_protocol,param_protocol,intent_protocol}.py` + `src/engine/params.py` + `src/engine/registry.py`（代码×参数联合指纹）+ `src/engine/coordinator.py` + 唯一公开门面 `src/engine/facade.py`。
  - **V2.1 只读数学内核**（`src/engine/v21/engine1_talent.py` & `engine2_fatigue.py`，公式零改动、SHA-256 锁定；Engine 1 先验参数经外部 `cfg` 安全注入，输出按指纹 L4 缓存零漂移加速）。
  - **引擎 2.5**（`src/engine/ml_readiness/`）：6 档战术位置代谢系数、年龄单调半衰期、地面/争顶解耦、Kalman/CUSUM、**Mundlak (1978) CRE 生理单调约束 Ridge & HistGBM**、跨俱乐部球场 GPS 航程、伤停与健康就绪严格解耦、在线全联赛语料 Walk-Forward 回测与单场无泄露体能审计。
  - **引擎 3.5 战术与阵容引擎**（`src/engine/tactical/` + `src/engine/simulation/`）：**多源可用性真相**（FotMob 阵容伤停 + 上场伤退 + Transfermarkt 俱乐部隔离融合）、**自适应 2D 匈牙利位置分配与双向主力伤缺净值反事实（`lineup_projector.py`，对称作用于基线与全部 What-If）**、教练战术画像（低位紧逼与高位逼抢分离）、双向 1D EB 残差交叉博弈、跨联赛多线赛程与积分环境因子、赛后临场偏离审计与 Walk-Forward 战术回测。
  - **引擎 4 严因果嵌套 CV 优化与消融引擎**（`src/engine/calibration/`）：基于 **Optuna（多变量分组 TPE + MedianPruner + Champion 热启动 + SQLite 断点续训 + SLSQP 局部精修）**、**比赛域 + 球员域双域严格嵌套 Purged Expanding Walk-Forward + Embargo**、**Tier 1/2/3 因果特征消融**、**嵌套内折特征选择多策略对比（S0/S1/S2）**、**市场赔率仅作外部校准基准（严禁入模）** 与 **单侧 95% 成对块状 Bootstrap + 切片非退化检验**，按 Stage A → B → C 分层正交校准全部引擎参数。
- **应用端与自治验收控制面（`src/app/` — 严禁直连 SQL/爬虫或引擎内部模块）**：
  - **V5.0 兼容性防火墙（`src/app/services/compatibility_service.py`）**：三态变更分级（`L0_PARAM` / `L1_ADDITIVE` / `L2_BREAKING` 硬阻断并生成确认单），覆盖契约数据类、报告键、引擎阶段、导出乘数与参数空间边界。
  - **`LIVE_STRICT` 四维独立验收套件（`src/app/services/acceptance_service.py` + `tests/acceptance/`）**：独立回归应用侧 **赛前报告（`match --mode preview`）** 与 **赛后复盘（`match --mode review`）**，覆盖 **准确度（Accuracy）**、**报告质量（Report Quality，含 10 项零假绿完整性门禁）**、**性能（Performance）** 与 **架构稳定性（Architecture Stability）** 四维打分及标杆场次零分裂 Diff。
  - **声明式意图与自治优化编排（`src/app/services/optimization_service.py`）**：支持 `run-intent` 驱动任意联赛/俱乐部数据采集、模型迭代与报告产出；优化链路全自动执行「入湖复用/缺口补采 → 完整性闸门 → Optuna 嵌套 CV 训练 → 兼容性门禁 → `LIVE_STRICT` 四维验收」；达显著改善且 4/4 全通过时才在隔离分支提交 L0 `ParamPack` 并发起 PR，否则**绝不发起 PR** 并完整落盘诊断报告至 `outputs/optimization/<run_id>/`。
  - `src/app/match_intel/`、`src/app/radar/`、`src/app/rendering/`、`src/app/cli.py`。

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

# 0. 五维全栈自检（日志 / 数据库与长期湖 / 引擎与参数注册表 / 应用 / 多 IDE 规范）
./scripts/run_agent.sh doctor --team ac_milan

# 1. 声明式意图执行（下游 Agent 任意指定采集目标、优化域与报告输出）
./scripts/run_agent.sh run-intent --intent-json '{"intent_id":"custom_run","execution_mode":"live","report":{"team_key":"sunderland","team_id":8472,"report_types":["preview"]}}'

# 2. 增量同步 + 数据完整性闸门 + 纯离线重建全量本地库
./scripts/run_agent.sh sync --team ac_milan --limit 15
./scripts/run_agent.sh verify --team ac_milan
./scripts/run_agent.sh rebuild-db --team ac_milan --all

# 3. 长期历史湖入库与复用状态（如本赛季意甲全部 20 队全部联赛比赛）
./scripts/run_agent.sh lake --action sync --team ac_milan --league serie-a --teams 20
./scripts/run_agent.sh lake --action status

# 4. 引擎 4 Optuna 自治参数优化（双域严格嵌套 CV → 兼容门禁 → LIVE_STRICT 四维验收 → 条件 PR / 诊断报告）
./scripts/run_agent.sh optimize --team ac_milan --league serie-a --teams 20 --targets all --n-trials 40 --mode live
./scripts/run_agent.sh optimize --team ac_milan --league serie-a --teams 20 --targets all --n-trials 40 --mode live --create-pr

# 5. 引擎契约兼容性门禁、LIVE_STRICT 四维独立验收与参数包版本管理/回滚
./scripts/run_agent.sh compat-check
./scripts/run_agent.sh accept --team ac_milan --mode live
./scripts/run_agent.sh params --action list
./scripts/run_agent.sh params --action resolve --team ac_milan

# 6. 全景报告 / 专业赛前前瞻（含双向伤停、What-If & 15m 节奏） / 赛后复盘 / 双引擎在线回测
./scripts/run_agent.sh analyze --team ac_milan
./scripts/run_agent.sh match --team ac_milan --mode preview
./scripts/run_agent.sh match --team ac_milan --mode preview --opponent Parma --formation 4-3-3 --rest-players "Rafael Leao"
./scripts/run_agent.sh match --team ac_milan --mode review
./scripts/run_agent.sh backtest-fatigue --team ac_milan
./scripts/run_agent.sh backtest-tactical --team ac_milan

# 7. L3/L4 衍生缓存管理与全量回归 + 四维验收 + 架构边界测试
./scripts/run_agent.sh cache --action status
pytest -v
```

