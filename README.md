# footballAnalysis

Framework-first 足球量化分析：双引擎（能力 / 负荷）产出长期画像，球探查询与赛前/赛中/赛后详细报告共用同一套 `MetricCard` 四态（`long / expected / actual / updated_long`）。战术剧本与 Dixon-Coles/MC 概率仅作附录。

## 快速开始

```bash
python -m pip install -r requirements.txt
# 刷新球队报告（需要网络与 Playwright）
python -m src.cli sync --team ac_milan --limit 15
python -m src.cli analyze --team ac_milan
```

仓库已带离线验收夹具：`outputs/*_report.json`、米兰 vs 帕尔马 HT/FT/audit。

## Framework 入口（优先）

```bash
# 球探
python -m src.cli scout --mode player --player "Adrien Rabiot" --team ac_milan --vs parma
python -m src.cli scout --mode compare --player "Adrien Rabiot" --player "Ardon Jashari"
python -m src.cli scout --mode rank --team ac_milan --line MID --by progression_passes_p90
python -m src.cli scout --mode gaps --home ac_milan --away parma

# 比赛详细报告（赛前 / 赛中 / 赛后一律出详细报告；brief 是已弃用的别名）
python -m src.cli report --phase pre  --home ac_milan --away parma
python -m src.cli report --phase live --home ac_milan --away parma \
  --snapshot outputs/ac_milan_vs_parma_ht_20261206.json
python -m src.cli report --phase post --home ac_milan --away parma \
  --snapshot data/fixtures/match_5749770_ft.json \
  --audit outputs/ac_milan_vs_parma_audit_20261206.json
```

产物：

| 路径 | 内容 |
|---|---|
| `outputs/reports/<phase>_<home>_vs_<away>_<日期>.html` | 给人看的主交付：一份报告，三类读者（球迷 / 教练 / 体育总监） |
| `outputs/reports/<phase>_<home>_vs_<away>_<日期>.md` | 同一份报告的 Markdown 版，章节和数字与网页版一致 |
| `outputs/briefs/<phase>_<home>_vs_<away>_<日期>.json` | 结构化数据（含 `audience_views`、`player_notes`） |
| `outputs/acceptance/` | 离线验收样本（人工核查清单由脚本代签），不是交付物，已加入 `.gitignore` |
| `outputs/scout/` | 球探查询结果 |

解读顺序固定为 **长期水平 → 本场预期 → 本场实际的偏离 → 赛后更新**；赛中的本场实际是临时数据。

## 一份报告，三类读者

报告开头是放行状态和“怎么读这份报告”，随后三个读者各有一节自己的结论，后面是三类读者共用的完整明细。

| 读者 | 这一节回答的问题 | 主要依据 |
|---|---|---|
| 球迷 | 这场比赛怎么看、该看谁、结果意味着什么 | 比赛事实、球队对比、球员档案、术语表 |
| 教练 | 对手哪里强、哪里能打、我的人能不能用 | 分线对位、球员档案、板凳与体能投影、交叉验证 |
| 体育总监 | 哪些球员是可靠资产、风险在哪、数据能信到什么程度 | 核心资产与风险台账、长期评分更新榜、数据来源与方法边界 |

- 每条结论都带数值依据和来源，和洞察同一套契约；`validate_brief` 对详细报告硬性要求三个视角齐全。
- 报告正文只用 `src/core/glossary.py` 里的中文名称，不出现字段名和状态码；没有数据写“—”，不写 0。
- 把数字说成文字（“很高”“强项”“更被看好”等）只按 `glossary.READING_RULES` 里的固定规则。
- 网页版顶部可以切换阅读模式，只看某一类读者相关的章节；默认显示全部内容，打印时也是全部内容。

## 硬验收闸门（长程自检）

```bash
python -m src.cli simulate          # A/B 场景 + C1 plan_checklist + D1 human-accept
python -m src.cli accept            # 真人级硬验收（含对抗 integrity）
python -m src.cli strict-accept     # 对抗+真人+simulate 代码硬验收 harness
python -m src.sim.plan_checklist
```

覆盖：
- 球探 A1–A4
- 赛事 B1–B3 + 口径一致 B4
- 定稿 C1 `plan_checklist`（文件面、雷达轴、简报章节、人工否决、假 0 分拦截、伤病 Expected 收缩等）
- 真人级 D1 `tests/test_human_accept_milan_parma.py`（雷达可用性、provisional、四态、口径、Moreira 半场噪声回归）
- 对抗 D0 `tests/test_adversarial_integrity.py`（空 brief / 无 Actual / 无 provisional / 假 0 分不得 false-green）
- 可读性 D2 `tests/test_report_readability.py`（三视角齐全且有数值依据、每个章节都渲染、正文无字段名和状态码、缺失值显示为“—”、离线验收样本不得覆盖正式报告）
- 通用性 D3 `tests/test_any_fixture.py`（交叉验证的判断由本场数据触发，换一场比赛不会因为写死的判断而失败）
- 可移植 D4 `tests/test_portable_package.py`（程序包在只有标准库的环境里复现参考结果、改动过程序文件会被发现、执行计划里的命令和字段都真实存在）

`STATUS` 必须为 `PASS`（`fail_count>0` 即失败；`NEEDS_REVIEW` 仅在无 FAIL 时允许；`APPROVED` 仅当 `STATUS==PASS`）。样例：`outputs/briefs/scenario_validate_ac_milan_vs_parma.json`、`outputs/briefs/plan_checklist_ac_milan_vs_parma.json`、`outputs/briefs/strict_acceptance_harness_ac_milan_vs_parma.json`。

```bash
python -m pytest -q
```

## 在聊天沙箱里运行（ChatGPT 等）

报告、球探和下面这几条命令只用 Python 标准库，可以在不能联网、不能安装依赖的沙箱里运行；`sync` / `verify` / `analyze` 需要浏览器驱动、数据库和网络，只能在本机运行。

```bash
python -m src.cli package      # 生成 dist/football_analyst_chatgpt.zip（程序 + 样例数据 + 执行计划 + 校验清单）
python -m src.cli doctor       # 程序包是否完整；样例报告在当前环境能否复现打包时的参考结果
python -m src.cli inventory    # 已有数据的球队和比赛，以及每种报告现成可用的命令参数
python -m src.cli ingest <文件>...   # 把上传的数据文件按内容识别后放到程序读取的位置（也接受 zip）
python -m src.cli show <报告.md> [--section 章节名 | --player 球员名] [--part N]   # 原文打印报告的一部分
```

部署步骤：把 zip 上传到对话（或放进 Project、自定义 GPT 的文件里），再把 `docs/chatgpt_execution_plan.md` 的全文粘贴给模型。沙箱不能取数：新比赛的球队长期数据、半场分析和全场原始数据要先在本机生成，再上传并用 `ingest` 归位。

## 架构分层

| 层 | 路径 | 职责 |
|---|---|---|
| L0–L1 | `src/engine1_talent.py`, `src/engine2_fatigue.py`, `src/fetcher_*` | 数据与冻结公式 |
| L2 框架核 | `src/core/` | MetricCard / expectancy / radar / insights / crosscheck / validate / glossary（指标与枚举的中文名称、白话解释、阅读规则） |
| L3 球探 | `src/scout/query.py` | player / compare / rank / gaps |
| L4 报告 | `src/briefing/` | pre / live / post 文档装配；`audience.py` 三视角解读层；`report_view.py` + `render.py` 渲染网页版和 Markdown 版 |
| L5 验收 | `src/sim/scenario_validate.py` | Milan–Parma 端到端门禁 |

遗留 `live_half_analyzer` / `post_match_audit` / `matchup_sim` 保留作深度附录；默认用户路径走 `report` / `scout`。

## Agent 规则

见 `.cursor/rules/football-analyst.mdc`：禁止心算编数、洞察须带 evidence、`FAIL` 禁止交付解读、报告须同时满足球迷 / 教练 / 体育总监三类读者。
