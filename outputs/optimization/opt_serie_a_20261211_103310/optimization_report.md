# V6.0 机器学习/强化学习参数优化、特征消融与四维独立验收报告（`opt_serie_a_20261211_103310`）

- **最终决策**：`NO_PR_NO_SIGNIFICANT_IMPROVEMENT`
- **评估协议**：`strict_nested_purged_walk_forward`（嵌套外层严格样本外验证，防超参泄漏）
- **是否发起 PR**：`否（维持当前 Champion，仅落盘诊断报告）`
- **优化指令**：全引擎分层 Optuna 参数校准 + 双范式离线 RL + 特征/策略评估
- **参数生效域**：`league:serie_a`（4 级继承：联赛级优先 + 全局兜底）
- **晋级引擎列表**：`无（未达显著性门槛或未通过验收）`

## 1. 长期历史数据库（Master Lakehouse）数据溯源与复用账本

| 维度 | 数值 |
| :--- | :--- |
| 长期主库路径 | `/home/antigravity/breeze2623-create/footballAnalysis/database/duckdb/master/historical_lake.duckdb` |
| 联赛 / 覆盖口径 | `serie-a` (ID=55, competition_only=True, season_only=True) |
| 覆盖球队数 / 目标完赛场次 | `20` 队 / `140` 场 |
| 长期库直接复用 / L1 离线解析 / 本次增量爬取 | `140` / `0` / `0` |
| 长期库沉淀实体（球员 / 教练 / 执教履历 / 射门 / 半场势头 / 时间线事件 / 光学追踪 / 赔率基线） | `1133` / `51` / `250` / `4672` / `320` / `2051` / `358` / `13` |
| 语料内容指纹 | `b8406601dc52931f6acd` |

## 2. Optuna 嵌套 Walk-Forward 精度、特征消融与模型策略对比

### 2.1 赛前期望与比分概率域（Strict Nested Outer-OOS: Champion vs Challenger）

| 指标 | Champion（当前基线） | Challenger（嵌套 OOS） | Full-Fit 诊断（非门禁） | 统计显著性与门禁 |
| :--- | ---: | ---: | ---: | :--- |
| 评估场次 N | 82 | 82 | 82 | `strict_nested_purged_walk_forward` |
| 3-way RPS (↓) | 0.20681 | 0.20681 | 0.20681 | Δ=0.0, 90%CI=[0.0, 0.0], P(改善)=0.0, 乐观偏差Gap=0.0 |
| Multiclass LogLoss (↓) | 0.94637 | 0.94637 | 0.94637 | 概率尖锐度 |
| 3-way Brier (↓) | 0.18581 | 0.18581 | 0.18581 | 综合概率误差 |
| 主胜 ECE 校准误差 (↓) | 0.09806 | 0.09806 | 0.09806 | 概率校准度 |
| NPxG MAE (↓) | 0.6231 | 0.6231 | 0.6231 | Δ=0.0 |
| 总进球预测偏差 Bias | -0.0602 | -0.0602 | -0.0602 | 接近 0 为优 |
| 切片非退化检查 | - | - | - | `PASS` (域门禁: `NO_PROMOTE`) |

### 2.2 球员体能 ML 域（Engine 2.5）

| 指标 | Champion | Challenger | 门禁说明 |
| :--- | ---: | ---: | :--- |
| 球员外场样本 N | 0 | 0 | 严格 Purged Walk-Forward |
| y_ath MAE (↓) | None | None | Δ=None, P(改善)=None |
| Spearman IC (↑) | None | None | 排序相关性 |
| 机能滑坡 Drop AUROC (↑) | None | None | 风险识别力 |
| 80% Conformal 实际覆盖率 | None | None | 生理单调性=`True`, 域门禁=`NO_PROMOTE` |

### 2.3 特征分层消融审计（Tier 1 硬因果 vs Tier 1+2 结构残差 vs Tier 1+2+3 全量）

| 特征层级配置 | 有效特征数 | Outer-OOS RPS (↓) | Outer-OOS NPxG MAE (↓) | ΔRPS vs Tier 1 | ΔMAE vs Tier 1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tier_1_hard_causal` | 17 | 0.20731 | 0.6269 | 0.0 | 0.0 |
| `tier_1_2_structural` | 38 | 0.20792 | 0.6186 | 0.00061 | -0.0083 |
| `tier_1_2_3_full` | 41 | 0.20795 | 0.6203 | 0.00064 | -0.0066 |

- **保留特征组（Retained）**：`baseline_eb, schedule_fatigue, availability_personnel_gap, home_away_venue_splits, half_momentum_quality, weather_climate`
- **剪枝/未填充特征组（Pruned / Unpopulated）**：`tactical_1d_residual, referee_penalty_strictness, squad_market_value_gap, gk_and_finishing_quality`

### 2.4 模型结构策略对比（严格 Outer-OOS）

| 模型策略 | 样本 N | Mean RPS (↓) | LogLoss (↓) | NPxG MAE (↓) |
| :--- | ---: | ---: | ---: | ---: |
| `S0_v32_static_venue` | 82 | 0.20681 | 0.94637 | 0.6231 |
| `S1_v5_dynamic_splits_rich_residual` | 82 | 0.20908 | 0.95265 | 0.6188 |
| `S2_v5_ewma_recency_weighted` | 82 | 0.20889 | 0.95278 | 0.6161 |

- **最优 OOS 策略**：`S0_v32_static_venue` | **推荐投产策略**：`S0_v32_static_venue`（显著性改善=`False`）

### 2.5 市场隐含赔率外部校准基线（Benchmark-Only，严禁入模）

- 暂无历史已完赛盘口重合样本（reason=`no_populated_historical_pre_odds`），赔率字段仅作独立校准基准、绝不进入模型训练特征。

### 2.6 Stage D 球员场景化上下文期望与多维雷达校准域（`engine_player_context`）

| 指标 | Champion（当前基线） | Challenger（嵌套 OOS） | 统计显著性与门禁说明 |
| :--- | ---: | ---: | :--- |
| 评估球员出场样本 N | 2850 | 2850 | `strict_nested_purged_walk_forward` |
| 多任务综合损失 Composite Loss (↓) | 0.30322 | 0.30473 | Δ=0.00151, 90%CI=[0.00095, 0.00216], P(改善)=0.0 |
| 评分期望 MAE (↓) | 0.5509 | 0.5517 | 全场评分校准精度（红牌豁免压缩） |
| 领先2+球短时替补(<30m) 评分 MAE (↓) | 0.319 (N=105) | 0.3202 (N=105) | 关键场景保真切片 |
| 进攻 / 推进 / 防守 泊松偏差 (↓) | 0.2329 / 0.61488 / 0.45556 | 0.23352 / 0.62049 / 0.45748 | 多维雷达上下文乘数 |
| 跑动强度战术基线损失 Effort Loss (↓) | 0.44266 | 0.44524 | 纯战术跑动期望（零 ATL/ACWR） |
| 密赛样本占比 / 留力先验锁 / 切片非退化 | - | - | congested=0.3185, locked=False, 切片=`PASS`, 域门禁=`NO_PROMOTE` |

### 2.7 Stage E 双范式离线强化学习体能策略域（`engine2_physical_rl`）

| 维度 / 策略 | 评估数值 | 门禁与诊断说明 |
| :--- | :--- | :--- |
| 投产策略模式 (`policy_mode`) | `CONSERVATIVE_RULE_FALLBACK` | 域门禁=`FALLBACK_OR_HOLD` |
| 主范式 Banister-MDP FQE-SN-DR (↑) | `0.051` (ESS=`314.37`) | vs 全勤基线 `0.06681`: ΔV=-0.01582, P(胜出)=0.0312, 显著=False |
| 挑战范式 PEVI-FQI FQE-SN-DR (↑) | `0.06888` (ESS=`493.3`) | vs 全勤基线 `0.06681`: ΔV=0.00207, P(胜出)=0.6538, 显著=False |
| 无奖励预测验证：跑动期望 OOS MAE (↓) | `1.0369` vs 基线 `1.0297` | 严格因果赛前特征（不含终场比分/节奏），独立于奖励权重 |
| 无奖励预测验证：伤停/崩盘风险 AUROC (↑) | 全量 `0.5883` ｜ 出场≥30m `0.4248` ｜ 纯新伤 `0.5087` | 单调逻辑回归风险模型（含出场曝光控制校验） |
| MDP 状态转移支持度与终态伤停 | 有效转移 `2503` / 全量 `3560` 条 ｜ 新发伤停：全量 `80` 例 / 有效转移 `77` 例（终态 `done=1`: `77`） | 高疲劳(`ATL≥90`)样本 `101` 条: `{'A0_REST': 5, 'A1_BENCH_SUB': 17, 'A2_STARTER_TACTICAL_CAP': 13, 'A3_STARTER_FULL': 66}` |

## 3. 逐引擎参数 Diff 明细

| 引擎域 | 参数名 | Champion | Challenger | 是否晋级生效 |
| :--- | :--- | ---: | ---: | :--- |
| `engine_player_context` | `att_cons_beta` | `-0.20946` | `-0.20894` | HELD (未过显著性) |
| `engine_player_context` | `att_lead1_late_beta` | `-0.28894` | `-0.28884` | HELD (未过显著性) |
| `engine_player_context` | `att_lead2_beta` | `-0.18582` | `-0.18585` | HELD (未过显著性) |
| `engine_player_context` | `att_man_up_beta` | `0.36601` | `0.36596` | HELD (未过显著性) |
| `engine_player_context` | `att_sub_beta` | `0.21721` | `0.21742` | HELD (未过显著性) |
| `engine_player_context` | `att_trail2_beta` | `-0.17633` | `-0.1764` | HELD (未过显著性) |
| `engine_player_context` | `def_lead1_late_beta` | `0.30673` | `0.30722` | HELD (未过显著性) |
| `engine_player_context` | `def_lead2_beta` | `0.07761` | `0.07756` | HELD (未过显著性) |
| `engine_player_context` | `def_man_down_beta` | `0.08843` | `0.08839` | HELD (未过显著性) |
| `engine_player_context` | `def_man_up_beta` | `-0.25817` | `-0.25815` | HELD (未过显著性) |
| `engine_player_context` | `def_poss_beta` | `0.29501` | `0.29517` | HELD (未过显著性) |
| `engine_player_context` | `eff_cons_beta` | `-0.31253` | `-0.31274` | HELD (未过显著性) |
| `engine_player_context` | `eff_lead2_beta` | `-0.32976` | `-0.3297` | HELD (未过显著性) |
| `engine_player_context` | `eff_man_down_beta` | `0.22462` | `0.22448` | HELD (未过显著性) |
| `engine_player_context` | `eff_man_up_beta` | `-0.21515` | `-0.21476` | HELD (未过显著性) |
| `engine_player_context` | `eff_poss_beta` | `-0.05023` | `-0.04697` | HELD (未过显著性) |
| `engine_player_context` | `eff_sub_burst_beta` | `0.19323` | `0.19239` | HELD (未过显著性) |
| `engine_player_context` | `eff_tempo_beta` | `0.2095` | `0.21009` | HELD (未过显著性) |
| `engine_player_context` | `eff_trail2_beta` | `-0.26575` | `-0.26585` | HELD (未过显著性) |
| `engine_player_context` | `prog_man_up_beta` | `0.13169` | `0.13171` | HELD (未过显著性) |
| `engine_player_context` | `prog_poss_beta` | `0.83378` | `0.83371` | HELD (未过显著性) |
| `engine_player_context` | `rating_cons_beta` | `-0.12968` | `-0.12927` | HELD (未过显著性) |
| `engine_player_context` | `rating_egd_beta` | `0.00231` | `0.00214` | HELD (未过显著性) |
| `engine_player_context` | `rating_net_beta` | `0.21886` | `0.22071` | HELD (未过显著性) |
| `engine_player_context` | `rating_sub_offset` | `-0.18609` | `-0.18597` | HELD (未过显著性) |

## 4. 契约兼容性预检（Compatibility Gate）

- **门禁状态**：`PASS_WITH_ADDITIONS` | **最高变更等级**：`L1_ADDITIVE` | **需人工确认**：`False`

## 5. 应用侧四维独立验收记分卡（赛前报告 + 赛后复盘）

| 独立验收维度 | 结果 | 得分 | 通过检查数 | 核心观测 / 失败项 |
| :--- | :--- | ---: | ---: | :--- |
| `accuracy` | **PASS** | 100.0 | 11/11 | 全部门禁通过 |
| `report_quality` | **PASS** | 100.0 | 45/45 | 全部门禁通过 |
| `performance` | **PASS** | 100.0 | 5/5 | 全部门禁通过 |
| `architecture_stability` | **PASS** | 100.0 | 3/3 | 全部门禁通过 |

### 5.1 V5.0 伤停真值隔离、首发槽位与双向数据完备性门禁审计

- **执行模式**：`LIVE_STRICT`
- **官方有效伤停/缺阵池人数**：`7` 人 | **伤员误入预计首发数**：`0` | **伤员误标健康90m数**：`0`
- **预计首发槽位完整性**：`11` 人（门将 `1` 人）
- **下轮对手双向数据完备性**：对手=`Napoli`，有效近期场次=`8` 场，对手主帅画像可用=`True`
- **主队全赛事完赛漏采场次**：`0` 场 | **What-If 真实轮休目标**：`['Christian Pulisic', 'Diego Moreira']`

### 5.2 标杆场次应用侧报告 Diff（赛前报告 & 赛后复盘）

```json
[
  {
    "report_type": "pre_match_preview",
    "opponent": "Napoli",
    "champion_win_pct": 25.3,
    "candidate_win_pct": 25.3,
    "delta_win_pct": 0.0,
    "champion_exp_npxg_for": 1.3,
    "candidate_exp_npxg_for": 1.3,
    "champion_exp_npxg_against": 1.98,
    "candidate_exp_npxg_against": 1.98,
    "champion_top_score": "1-1",
    "candidate_top_score": "1-1"
  },
  {
    "report_type": "post_match_review",
    "match_id": 6112256,
    "opponent": "Sunderland",
    "score": "3-0",
    "champion_adjusted_net_npxg": 1.14,
    "candidate_adjusted_net_npxg": 1.14,
    "champion_actual_npxg": "2.54-0.42",
    "candidate_actual_npxg": "2.54-0.42"
  }
]
```
