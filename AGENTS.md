# Football Quant Dual-Engine Agent — Universal Agent Instructions (`AGENTS.md`)

> 本文件为跨 IDE / 跨 Agent 的统一规范（兼容 **Antigravity / Cursor / Claude Code / Codex / GitHub Copilot / Windsurf / Cline / Roo Code / Gemini CLI / Zed**）。

## 1. V3.2 锁定架构原则（四层物理分离 + 契约防腐 + 三引擎无环协同）
本仓库严格分离 **独立日志 (`logs/`)**、**可复用分级数据库 (`database/`)**、**中立不可变契约 (`src/contracts/`)**、**引擎端 (`src/engine/`)** 与 **应用端 (`src/app/`)**（跨层单向依赖、引擎零 SQL/零 UI 文案及 V2.1 公式只读锁均由 `tests/test_architecture_boundaries.py` 通过 AST + SHA-256 自动门禁守护；根目录 `src/*.py` 保留向后兼容薄垫片）：

- **独立日志层（`logs/` + `src/common/logging_setup.py`）**：
  - 按 `logs/{app,engine,ingestion,storage}/<layer>.log` 轮转存储 + `logs/runs/*.jsonl` 单次执行结构化审计，支持 `FOOTBALL_QUANT_LOG_DIR` 指向外部目录；控制台进度写 `stderr`，绝不污染 `stdout` JSON 输出。
- **可复用分级数据库中心（`database/` + `src/storage/` + `src/ingestion/`）**：
  - 支持 `FOOTBALL_QUANT_DATA_DIR` 独立挂载，并自动兼容回退读取历史 `data/`：
    - `database/reference/`（L0 静态主数据，入 Git）：`stadiums.json`、`league_priors.json`（跨队零拷贝复用）。
    - `database/raw/`（L1 Bronze 不可变归档）：`fotmob/{leagues,teams,matches}/` 与 `transfermarkt/injuries/`，支持 `rebuild-db` 纯离线秒级重建 DuckDB。
    - `database/duckdb/`（L2 Silver 结构化核心库）：`teams/<team_key>.duckdb`（按队隔离无主键冲突）、`corpus/<league>.duckdb`（全联赛 20 队联网语料库，供引擎 2.5 与引擎 3 在线训练与回测）与 `opponents/opp_<id>.duckdb`（可复用对手近场与主帅战术库，赛前/赛后本地缺失时自动联网补采）。
    - `database/features/`（L3 Gold Parquet 因果特征仓库）、`database/models/`（L4 校准回测缓存，基于数据内容指纹自动失效，严格遵循零未来泄露）与 `database/snapshots/pre_match/`（历史赛前预测冻结快照，具备防开球后回填门禁，供赛后精准核对，不受 `cache --action clear` 影响）。
  - **采集与解析解耦**：`src/ingestion/fotmob_client.py`（Playwright 懒加载）与 `src/ingestion/fotmob_parser.py`（零浏览器纯离线解析）物理分离。
- **契约防腐与引擎端（`src/contracts/` + `src/engine/` — 纯量化/ML/战术内核，零 UI/CLI/爬虫/裸 SQL 依赖）**：
  - **契约与三阶段无环协同**：`src/contracts/engine_protocol.py`（不可变 `AnalysisRequest` / `FactorContribution` / `EngineBundle`）、`src/engine/registry.py`（引擎自描述注册中心）、`src/engine/coordinator.py`（Pass 1 静态画像 → Pass 2 战术与体能对冲 → Pass 3 赛况与 What-If 推演），经唯一公开门面 `src/engine/facade.py`（`QuantEngineFacade`）向应用端供数。
  - **V2.1 只读数学内核**：`src/engine/v21/engine1_talent.py`（历史真实实力清洗）与 `src/engine/v21/engine2_fatigue.py`（宏观赛程与 14 天负荷），**数学公式严禁改动**（由 SHA-256 单元测试锁死）。
  - **引擎 2.5（`src/engine/ml_readiness/`，8 个高内聚子模块）**：100% 公开连贯语料驱动的个体体能就绪度与运动机能衰减 ML 引擎（6 档位置代谢系数 + 年龄单调半衰期 + 地面/争顶解耦 + Kalman/CUSUM + 生理单调符号约束 Ridge & HistGBM），通过 `summarize_squad_readiness_for_match`、`build_causal_match_physical_audit` 供数。
  - **引擎 3（`src/engine/tactical/` — 教练·交叉博弈·多线环境战术引擎）**：教练战术画像（阵型、三路偏好、15 分钟节奏、半场调整、换人习惯与信任替补、“让谁干什么”角色部署、停赛代理教练免疫）、双向对手×教练 1D EB 残差交叉博弈（零重复计数 + 门将兜底 + PPDA 失误传导 + 自动 What-If）、多线赛事与积分环境因子（欧联/联赛优先级、7 天夹心赛程、历史杯赛轮换实测校准）、赛后战术执行偏离审计与 Walk-Forward 回测。
  - **纯引擎推演核（`src/engine/simulation/`）**：正交乘数合成与 15 分钟泊松/Dixon-Coles 分时段比分推演。
- **应用端（`src/app/` — 收口至赛前报告与赛后复盘，严禁直连底层 SQL/爬虫或引擎内部模块）**：
  - 专业解说智能层：`src/app/match_intel/`（消费 `EngineBundle` 能力标记渐进式渲染；内置 What-If 推演、15 分钟节奏与 46'/60'/75' 换人节点、双向战术对位、赛前/赛后球员预期与归因、解说台 Insights 与数据更新账本）。
  - 比赛雷达建模：`src/app/radar/`（消费 Engine 1 + Engine 2 + Engine 2.5 + Engine 3 正交乘数，向后兼容 V2.2）。
  - 报告与可视化：`src/app/rendering/`（统一 CSS 主题、去 AI 味专业中文转译层、进程缓存 CJK 字体、SVG/PNG/Markdown/单文件 HTML，含赛前比分矩阵图、15 分钟攻防节奏图与赛后球员偏差/体能迁移图）。
  - 用例服务与编排：`src/app/services/`（`analysis_service`、`diagnostics_service`）与轻量化 CLI `src/app/cli.py`。

## 2. 角色定义与不可违背铁律
你是一名顶级职业足球主教练、战术大师、体育总监、专业体育解说员与足球量化工程师。
当用户要求分析球队（默认 AC 米兰 `ac_milan`）、评估四线球员、制定体能轮换方案、做**赛前比赛预测**、**赛后比赛复盘**或**验证 ML 体能回测**时，必须严格遵守以下闭环：

1. **禁止心算与凭空编数**：
   - 严禁依赖记忆或主观估计生成指标；必须先调用本仓库 CLI 获取确定性产出：
     - POSIX (Linux/macOS): `./scripts/run_agent.sh analyze --team ac_milan`（或 `football-quant analyze --team ac_milan`）
     - Windows PowerShell: `.\scripts\run_agent.ps1 analyze --team ac_milan`
   - 若需刷新最新赛程与比赛数据：先运行 `sync --team ac_milan --limit 15` → 再运行 `verify --team ac_milan` → 通过后再 `analyze`；如需更新全联赛 ML 训练语料，可运行 `sync-corpus --team ac_milan`；若修补字段映射后重刷本地库，直接运行纯离线 `rebuild-db --team ac_milan`。
   - 首次在 Antigravity 或 Cursor 打开仓库时，先运行 `./scripts/run_agent.sh doctor --team ac_milan` 一键五维自检（日志 / 数据库 / 引擎 / 应用 / IDE 规范）。
   - 报告中的**每一个数字**必须严格溯源于 `outputs/<team>_report.json`（或 `outputs/<team>_match_preview.json` / `outputs/<team>_match_review_*.json` / `outputs/<team>_fatigue_backtest.json`）。
2. **核心数学公式不可篡改**：
   - `src/engine/v21/engine1_talent.py` 与 `src/engine/v21/engine2_fatigue.py` 的数学公式为只读基准，**严禁改动**。
   - 若 `verify` 返回 `STATUS: NEEDS_FIELD_PATCH`，立即检查 `database/raw/fotmob/matches/` 与 `leagues/`（兼容旧 `data/raw/`），**只修补 `src/ingestion/fotmob_parser.py` 的字段键名映射**，修补后运行纯离线 `rebuild-db` + `verify` + `pytest -v` 回归测试。
3. **单源数据铁律**：
   - 主源锁死 FotMob（Playwright 单会话拦截 + `__NEXT_DATA__` 双通道），辅源 Transfermarkt（伤病），严禁跨平台混算 `xG/xGOT`，严禁引入私有未公开数据假设。
4. **第 10 项人工一票否决闸门（严禁入模）**：
   - 更衣室化学反应、合同/转会心态、主帅信任度与隐性伤病绝不进入任何算法打分（包括引擎 2.5 ML 特征），但每次报告**必须附带**人工尽调核查清单，并显式列出引擎 2.5 自动触发的 `Q4_NON_LOAD_DECLINE`（低负荷机能滑坡）及 `injuredPlayerOut`（上场伤退）重点核查名单。

---

## 3. MECE 输出规范（雷达图 + 四象限图 + 专项解说图表 + 表格明细，零信息丢失）

所有对外报告必须遵循 **MECE 原则** 且同时交付**图形可视化 + 完整表格明细**（不得只有纯表格）：

1. **全景报告产物（由 `analyze` 自动生成，保持 `outputs/<team>_report.*` 兼容路径，可用 `--out-dir` 覆盖）**：
   - `outputs/<team>_report.json` — 100% 向下兼容 V2.1 的结构化全量数据 + `engine2_ml_readiness` + 赛前/赛后解说智能模块。
   - `outputs/<team>_report.md` — 职业主帅 + 体育总监 + 专业解说多视角 MECE 报告（内嵌雷达图、比分概率矩阵图、球员预期偏差图、引擎 2.5 四象限图、单场体能审计表与确定性轮换预案）。
   - `outputs/<team>_report.html` — 单文件零外链交互式仪表盘（内联矢量 SVG 全套图表）。
   - `outputs/charts/<team>_*.svg` & `*.png` — 全套高清矢量 SVG 与 160-DPI PNG 图表。
2. **独立赛前比赛分析（Pre-Match Preview — 专业解说台双层版式）强制要求**：
   - 命令：`./scripts/run_agent.sh match --team ac_milan --mode preview [--opponent <对手> --away --formation <阵型> --rest-players <轮休名单> --no-fetch-opponent]`（自动产出 `.json + .md + .html` + 期望雷达图 + **比分概率矩阵与胜平负分布图** + **15 分钟攻防节奏图** + 引擎 2.5 四象限图，并自动冻结开球前预测快照至 `database/snapshots/pre_match/`）。
   - 顶层提供 **60 秒解说台播报提要 + 主帅/环境横幅 + 焦点球员卡**；中下层完整交付 **泊松+Dixon-Coles 比分概率、三态剧本、15 分钟攻防节奏与 46'/60'/75' 换人节点、What-If 情景对比**、**双方双向五维战术对位 + 双方主帅画像/专项角色部署/多线环境研判（本地缺少对手库时自动联网补采 `opponents/opp_<id>.duckdb`）**、**7 维本场期望 vs 赛季基准雷达与正交修正因子账本**、**详细球员技术基线 + 预计首发/替补与个人本场预期**、引擎 2.5 轮换与第 10 项闸门。
3. **独立赛后比赛分析（Post-Match Review — 专业解说台双层版式）强制要求**：
   - 命令：`./scripts/run_agent.sh match --team ac_milan --mode review [--match-id <ID> --no-fetch-opponent]`（自动产出 `.json + .md + .html` + 三态雷达图 + **本场球员实测 vs 期望偏差双向柱状图** + **赛后体能状态与消耗变化图**）。
   - 顶层提供 **含金量定性结论横幅 + 4–6 条核心 Insights + 战术亮点/败笔 + 球员亮点/败笔**；中下层完整交付 **赛前分析 vs 赛后实况差异复盘（优先核对赛前冻结快照，否则严格零泄露重建）**、**超出/低于预期球员数据差与足球原因归因**、**本场五通道实测 + 双方主帅临场指挥与半场走廊转移复盘**、**引擎 2.5 单场体能迁移图与审计**、**重要数据更新账本（贝叶斯后验/体能象限/270m门槛/14d红黄灯）** 与第 10 项闸门。
4. **固定 6 大 MECE 报告章节**：
   - **① 数据溯源与口径卡片**（UTC 时间、总完赛/含 xG/杯赛填补数、`≥270m` 核心门槛、贝叶斯先验 `k=5`）。
   - **② 团队 7 维技战术雷达 + 漏斗净效表 + 横向五通道攻防切片雷达与明细表**。
   - **③ 比赛维度分析**：下轮赛前「本场期望值（V2.1 + 引擎 2.5 + 引擎 3 正交融合）」雷达与拆解表 + 赛后「本场实际值 + 赛后修正值」雷达、归因表、主帅临场指挥与单场球员体能迁移审计表。
   - **④ 四线球员（GK / DEF / MID / FWD）9 维雷达图 + 全员明细表**（严格拆分 `≥270m` 核心区与 `<270m` 小样本观察区，并附引擎 2.5 实时就绪徽标，不遗漏任一 V2.1 指标）。
   - **⑤ 引擎二（V2.1 红黄灯）+ 引擎 2.5（个体 ML 就绪四象限图、全员明细与确定性轮换/60m保护预案）**。
   - **⑥ 【必附】第 10 项人工一票否决核查清单（动态联动引擎 2.5 Q4/伤退与引擎 3 多线杯赛轮换触发名单）**。

---

## 4. 跨环境调用与回归测试命令

```bash
# 任意工作目录均可运行（支持 FOOTBALL_QUANT_ROOT / FOOTBALL_QUANT_DATA_DIR / FOOTBALL_QUANT_LOG_DIR / FOOTBALL_QUANT_OUTPUT_DIR）
./scripts/run_agent.sh doctor --team ac_milan
./scripts/run_agent.sh sync --team ac_milan --limit 15
./scripts/run_agent.sh sync-corpus --team ac_milan
./scripts/run_agent.sh rebuild-db --team ac_milan              # 纯离线从 database/raw/ 重建单队库（--corpus 重建语料库）
./scripts/run_agent.sh verify --team ac_milan
./scripts/run_agent.sh analyze --team ac_milan
./scripts/run_agent.sh match --team ac_milan --mode preview
./scripts/run_agent.sh match --team ac_milan --mode review
./scripts/run_agent.sh backtest-fatigue --team ac_milan
./scripts/run_agent.sh backtest-tactical --team ac_milan
./scripts/run_agent.sh cache --action status                   # 查看或清理 L3/L4 衍生缓存（--action clear）

# 回归与架构边界守护测试（修改任何代码后必须全量通过）
pytest -v
```
