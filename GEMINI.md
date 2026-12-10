# Gemini / Antigravity Project Instructions

请完整遵循仓库根目录的 [`AGENTS.md`](./AGENTS.md) 规范（V5.0 锁定脚手架与数据流护栏 + 开放声明式数据目标：独立日志 `logs/` + 分级可复用数据库与长期主历史湖 `database/` + 中立契约 `src/contracts/` + 四引擎 `src/engine/`（含引擎 2.5 Mundlak CRE、引擎 3.5 2D 阵容推演与多源伤停真相、引擎 4 Optuna 严因果嵌套 CV）+ 兼容性防火墙 / `LIVE_STRICT` 四维验收 / 声明式 `run-intent` 应用端 `src/app/` 严格分离）。

## 快捷工作流
1. 一键五维全栈自检：`./scripts/run_agent.sh doctor --team ac_milan`
2. 声明式意图一站式执行（任意联赛/俱乐部采集 → 模型迭代 → 报告/验收）：`./scripts/run_agent.sh run-intent --intent-json '<JSON>'`
3. 同步并校验数据：`./scripts/run_agent.sh sync --team ac_milan --limit 15 && ./scripts/run_agent.sh verify --team ac_milan`
4. 纯离线从 `database/raw/` 重建全量本地库（单队 / 对手 / 语料 / 长期湖）：`./scripts/run_agent.sh rebuild-db --team ac_milan --all`
5. 长期历史湖入库与状态查询：`./scripts/run_agent.sh lake --action sync --team ac_milan --league serie-a --teams 20` / `./scripts/run_agent.sh lake --action status`
6. 引擎 4 Optuna 自治参数优化（双域嵌套 CV + 兼容门禁 + `LIVE_STRICT` 四维独立验收 + 条件 PR / 诊断报告）：`./scripts/run_agent.sh optimize --team ac_milan --league serie-a --teams 20 --targets all --n-trials 40 --mode live [--create-pr]`
7. 契约兼容性预检、四维独立验收与参数包管理/回滚：`./scripts/run_agent.sh compat-check` / `./scripts/run_agent.sh accept --team ac_milan --mode live` / `./scripts/run_agent.sh params --action list`
8. 生成全景报告 / 专业赛前前瞻 / 专业赛后复盘：`./scripts/run_agent.sh analyze --team ac_milan` / `./scripts/run_agent.sh match --team ac_milan --mode preview` / `./scripts/run_agent.sh match --team ac_milan --mode review`
9. 引擎 2.5 & 引擎 3.5 Walk-Forward 回测与衍生缓存管理：`./scripts/run_agent.sh backtest-fatigue --team ac_milan` / `./scripts/run_agent.sh backtest-tactical --team ac_milan` / `./scripts/run_agent.sh cache --action status`
10. 回归、四维验收与架构边界验证：`pytest -v`

## 硬约束
- 不改动 `src/engine/v21/engine1_talent.py` 和 `src/engine/v21/engine2_fatigue.py` 的数学公式（SHA-256 锁定）；字段漂移仅修补 `src/ingestion/fotmob_parser.py`。
- 仅硬编码脚手架、管道契约与防崩坏护栏，严禁对联赛/俱乐部/对手/阵型做隐式硬编码锁死；未知联赛快速报错，任意俱乐部通过 `resolve_or_build_team_config` 动态解析。
- 引擎 2.5（`src/engine/ml_readiness/`）、引擎 3.5（`src/engine/tactical/`）与引擎 4（`src/engine/calibration/`）100% 基于公开连贯 FotMob/TM 数据，严禁未来泄露、严禁将赔率或第 10 项人工尽调信号写入算法或优化目标；应用端仅通过 `src/engine/facade.py` 消费引擎输出。
- 任何引擎变更发布前须通过 V5.0 `compat-check`（遇 L2 破坏性变更硬阻断并提前人工确认）与 `LIVE_STRICT` 四维独立验收（含 10 项完整性门禁）；参数优化未达单侧 95% 显著改善或未通过验收时**不发起 PR**，仅落盘完整诊断报告。
- 输出严格遵循 MECE 原则，去 AI 味专业中文解说风格，包含雷达图/四象限图/15m节奏图/专项解说图与完整表格明细，不丢失任何 V2.1 指标，并动态附带第 10 项人工尽调清单。
