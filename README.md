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
- **引擎 2.5（`src/engine2_ml_readiness.py` — 公开数据个体体能就绪度与运动机能衰减 ML 引擎，与 V2.1 并列展示）**：
  - 100% 基于 FotMob 公开连贯语料（支持 `sync-corpus` 构建全联赛 20 队全赛事 `data/corpus.duckdb`），绝不依赖私有 GPS/伤病 CSV，亦不改动 V2.1 数学内核。
  - **六档战术位置生理代谢权重**（`GK 0.25×` 门将专用爆发负荷、`CB 0.85×`、`ST 0.95×`、`AM_W 1.05×`、`CM_DM 1.10×`、`WB_FB 1.12×`）+ **年龄单调恢复半衰期 $\tau(\text{age})$** + 比赛强度/天气修正的 Banister `ATL / CTL / ACWR`。
  - **纯事件运动机能衰减检测**：严格拆分地面对抗与静态争顶、跑动覆盖代理（回收/触球/禁区触球/防守动作）与神经肌肉失误，经严格因果上下文去噪与个人基线对齐后，通过 **1D Local Level + Trend Kalman 滤波**与**单边负向 CUSUM** 捕捉持续下滑。
  - **防生理反号机器学习集成**：**生理单调符号约束层级贝叶斯 Ridge (`SignConstrainedHierarchicalRidge`)** + **单调约束 `HistGradientBoostingRegressor`**，通过严格时间前向滚动（Walk-Forward）交叉验证与公开伤退/伤缺事件（`injuredPlayerOut` / `unavailable`）检验外部效度，并输出 80% 保形预测区间、四象限图（`Q1 充沛稳健 / Q2 负荷过载 / Q3 疲劳崩盘 / Q4 非赛程滑坡触发第 10 项人工核查`）与出场分钟上限建议。

### 2. 应用层升级（MECE 雷达图 + 引擎 2.5 联动 + 独立单场简报）
- **引擎/应用严格分离**：数据仓储与引擎一/二/2.5 通过标准契约（`summarize_squad_readiness_for_match`、`build_causal_match_physical_audit`）向应用层供数；当引擎 2.5 缺省时自动降级兼容 V2.2。
- **全景多格式输出**（`./scripts/run_agent.sh analyze --team ac_milan` 自动生成）：
  - `outputs/<team>_report.json`（100% 向下兼容 V2.1 字段 + 雷达、赛前/赛后、单场体能审计及 `engine2_ml_readiness` 扩展）
  - `outputs/<team>_report.md`（雷达图 + 四象限体能图 + 5.4 确定性轮换预案 + 四线实时 ML 就绪徽标 + 明细表）
  - `outputs/<team>_report.html`（单文件零外链交互式仪表盘，内联矢量 SVG 与顶部 6 卡 KPI）
  - `outputs/charts/<team>_*.svg` & `*.png`（双格式矢量 SVG + 160-DPI PNG）
- **独立赛前简报（Pre-Match Preview：`match --mode preview`）**：
  - 自动产出 `outputs/<team>_match_preview.{json,md,html}` + 7 维期望雷达图 + 引擎 2.5 四象限图；透明拆解 **V2.1 宏观赛程乘数 → 引擎 2.5 正交个体就绪乘数**（门将 `0.25×` 零污染外场压迫）与四线就绪度。
- **独立赛后复盘（Post-Match Review：`match --mode review`）**：
  - 自动产出 `outputs/<team>_match_review_<id>.{json,md,html}` + 三态雷达图（无泄露赛前期望 vs 本场实际 vs 赛后修正）+ **引擎 2.5 单场球员体能迁移审计表**（赛前无泄露 → 场内实绩/伤退 → 赛后更新）与赛季贝叶斯后验更新。

### 3. 全主流 IDE / AI Agent 开箱兼容（Antigravity & Cursor 实测）
已内置统一指令规范、一键全栈自检（`doctor`）与跨平台入口，无论从何工作目录调用均可正常运行：
- 通用规范：`AGENTS.md`（Antigravity / Cursor / Codex / Roo Code / Zed / Copilot）
- IDE / Agent 适配：`.cursor/rules/football-analyst.mdc`、`.agent/skills/football-analyst/SKILL.md`、`GEMINI.md`、`CLAUDE.md`、`.github/copilot-instructions.md`、`.windsurfrules`、`.clinerules`
- 便携调用：`./scripts/run_agent.sh`（Linux/macOS）、`.\scripts\run_agent.ps1`（Windows）、`football-quant`（`pip install -e .` 后全局可用）与 `FOOTBALL_QUANT_ROOT` 环境变量。

## 快速开始

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
playwright install chromium

# 0. 一键全栈引擎 + 应用 + 多 IDE 环境自检（Antigravity / Cursor 开箱首跑）
./scripts/run_agent.sh doctor --team ac_milan

# 1. 小样本点火同步 + 强制自检闸门
./scripts/run_agent.sh sync --team ac_milan --limit 5
./scripts/run_agent.sh verify --team ac_milan

# 2. 全量增量同步（近 15 场）+ 构建全联赛公开训练语料（可选，供引擎 2.5 跨队泛化）
./scripts/run_agent.sh sync --team ac_milan --limit 15
./scripts/run_agent.sh sync-corpus --team ac_milan --teams 20 --matches-per-team 30

# 3. 双引擎 + 引擎 2.5 ML 体能全景报告 & Walk-Forward 回测报告
./scripts/run_agent.sh analyze --team ac_milan
./scripts/run_agent.sh backtest-fatigue --team ac_milan

# 4. 独立单场分析简报（JSON + MD + HTML + 图表：赛前期望值 / 赛后实际值+修正值+体能审计）
./scripts/run_agent.sh match --team ac_milan --mode preview
./scripts/run_agent.sh match --team ac_milan --mode review

# 5. 回归测试
pytest -v
```
