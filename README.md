# Football Quant Dual-Engine Agent（现代足球技战术与双引擎量化分析 Agent）

基于 **V2.1 双引擎量化核心（只读数学内核）** 构建，并在输出层与工程便携性上升级至 **MECE 雷达图 + 表格明细全景版** 与 **全主流 IDE / Agent 开箱即用兼容**。

## 核心架构与特性

### 1. 双引擎确定性核心（V2.1 原生公式零漂移）
- **引擎一（`src/engine1_talent.py` — 历史真实实力清洗）**：
  - 贝叶斯平滑基准（$k=5$）、对手实力修正超额攻防、运动战 / 定位球 / 点球三本账拆分、纯射术（`xGOT - xG`）、门将拯救（`Goals Prevented`）。
  - 11v11 红牌过滤、比分状态加权（`±1球=1.0 / ±2球=0.7 / ≥3球=0.3`）、动态球宽（68 / 100）横向五通道空间切片。
  - 四线球员（`GK / DEF / MID / FWD`）900 分钟滑动窗口 9 维画像（主力核心 `≥270m` vs 小样本观察 `<270m`、`On-Off NPxG Diff`、滚动近 15 场评分 `CV`、大名单出勤率 + TM 肌肉伤史）。
  - **第 10 项人工一票否决闸门严格不入算法**，必附于报告末尾。
- **引擎二（`src/engine2_fatigue.py` — 赛前疲劳与消耗动态折损）**：
  - 全赛事时间轴休整小时数（`<72h` 红区）、相对对手休息差（`Rest Diff`）、7 天客场往返航程（Haversine）、上场物理消耗强度（对手逼抢指数、对抗密度、加时 / 少打一人 / `<38%` 低控球；杯赛缺 xG 自动用近 10 场中位数填补并标 `imputed_flag=1`）、过去 14 天红黄绿灯分钟负荷榜（`≥315m` 红灯 / `≥225m` 黄灯）。

### 2. MECE 输出升级（雷达图展示 + 完整表格明细）
- **全景多格式输出**（`python -m src.cli analyze --team ac_milan` 自动生成）：
  - `outputs/<team>_report.json`（100% 向下兼容 V2.1 字段 + 雷达与赛前/赛后扩展）
  - `outputs/<team>_report.md`（雷达图 + 明细表 MECE 专业双视角报告）
  - `outputs/<team>_report.html`（单文件零外链交互式仪表盘，内联矢量 SVG）
  - `outputs/charts/<team>_*.svg` & `*.png`（双格式矢量 SVG + 160-DPI PNG，覆盖球队 7 维、五通道、赛前期望、赛后复盘、四线球员与 14 天疲劳负荷）
- **赛前比赛分析（Pre-Match Preview）**：
  - 在 7 维 MECE 雷达图中叠加展示 **「球队赛季基准」vs「本场期望值 (Match Expected)」**（融合对手平滑基准、主客场与引擎二体能乘数），下方配完整 7 维拆解表。
- **赛后比赛复盘（Post-Match Review）**：
  - 在同一 7 维 MECE 雷达图中叠加展示 **「赛前期望（虚线参考）」vs「本场实际值 (Match Actual)」vs「赛后修正值 (Post-Match Denoised Adjusted)」**（无数据泄露重构赛前期望，并通过对手强度、11v11/红牌、比分状态加权与体能折损去噪得到赛后修正值），下方配三态明细表与赛季贝叶斯后验更新。

### 3. 全主流 IDE / AI Agent 开箱兼容
已内置统一指令规范与跨平台入口，无论从何工作目录调用均可正常运行：
- 通用规范：`AGENTS.md`（Codex / Antigravity / Roo Code / Zed / Amp / OpenCode / Copilot）
- IDE / Agent 适配：`.cursor/rules/football-analyst.mdc`、`CLAUDE.md`、`GEMINI.md`、`.github/copilot-instructions.md`、`.windsurfrules`、`.clinerules`、`.agent/skills/football-analyst/SKILL.md`
- 便携调用：`./scripts/run_agent.sh`（Linux/macOS）、`.\scripts\run_agent.ps1`（Windows）、`football-quant`（`pip install -e .` 后全局可用）与 `FOOTBALL_QUANT_ROOT` 环境变量。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
playwright install chromium

# 1. 小样本点火同步 + 强制自检闸门
./scripts/run_agent.sh sync --team ac_milan --limit 5
./scripts/run_agent.sh verify --team ac_milan

# 2. 全量增量同步（近 15 场）+ 双引擎 MECE 雷达/表格报告
./scripts/run_agent.sh sync --team ac_milan --limit 15
./scripts/run_agent.sh analyze --team ac_milan

# 3. 专项比赛分析（赛前期望值 / 赛后实际值+修正值）
./scripts/run_agent.sh match --team ac_milan --mode preview
./scripts/run_agent.sh match --team ac_milan --mode review

# 4. 回归测试
pytest -v
```
