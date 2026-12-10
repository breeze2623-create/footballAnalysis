# V5.0 机器学习参数优化、特征消融与四维独立验收报告（`opt_serie_a_20261210_162426`）

- **最终决策**：`NO_PR_NO_SIGNIFICANT_IMPROVEMENT`
- **评估协议**：`strict_nested_purged_walk_forward`（嵌套外层严格样本外验证，防超参泄漏）
- **是否发起 PR**：`否（维持当前 Champion，仅落盘诊断报告）`
- **优化指令**：全引擎分层 Optuna 参数校准 + 特征/策略评估
- **参数生效域**：`league:serie_a`（4 级继承：联赛级优先 + 全局兜底）
- **晋级引擎列表**：`无（未达显著性门槛或未通过验收）`

## 1. 长期历史数据库（Master Lakehouse）数据溯源与复用账本

| 维度 | 数值 |
| :--- | :--- |
| 长期主库路径 | `/home/antigravity/breeze2623-create/footballAnalysis/database/duckdb/master/historical_lake.duckdb` |
| 联赛 / 覆盖口径 | `serie-a` (ID=55, competition_only=True, season_only=True) |
| 覆盖球队数 / 目标完赛场次 | `20` 队 / `140` 场 |
| 长期库直接复用 / L1 离线解析 / 本次增量爬取 | `140` / `0` / `0` |
| 长期库沉淀实体（球员 / 教练 / 执教履历 / 射门 / 半场势头 / 赔率基线） | `1084` / `49` / `248` / `4556` / `312` / `13` |
| 语料内容指纹 | `eab734b0bfe474577e00` |

## 2. Optuna 嵌套 Walk-Forward 精度、特征消融与模型策略对比

### 2.1 赛前期望与比分概率域（Strict Nested Outer-OOS: Champion vs Challenger）

| 指标 | Champion（当前基线） | Challenger（嵌套 OOS） | Full-Fit 诊断（非门禁） | 统计显著性与门禁 |
| :--- | ---: | ---: | ---: | :--- |
| 评估场次 N | 82 | 82 | 82 | `strict_nested_purged_walk_forward` |
| 3-way RPS (↓) | 0.2068 | 0.20407 | 0.20305 | Δ=-0.00272, 90%CI=[-0.00703, 0.00097], P(改善)=0.8825, 乐观偏差Gap=0.00102 |
| Multiclass LogLoss (↓) | 0.9464 | 0.93987 | 0.9367 | 概率尖锐度 |
| 3-way Brier (↓) | 0.1858 | 0.18412 | 0.18332 | 综合概率误差 |
| 主胜 ECE 校准误差 (↓) | 0.09797 | 0.08208 | 0.06433 | 概率校准度 |
| NPxG MAE (↓) | 0.6234 | 0.6085 | 0.6003 | Δ=-0.01487 |
| 总进球预测偏差 Bias | -0.0597 | -0.1755 | -0.2684 | 接近 0 为优 |
| 切片非退化检查 | - | - | - | `PASS` (域门禁: `NO_PROMOTE`) |

### 2.2 球员体能 ML 域（Engine 2.5）

| 指标 | Champion | Challenger | 门禁说明 |
| :--- | ---: | ---: | :--- |
| 球员外场样本 N | 1688 | 1688 | 严格 Purged Walk-Forward |
| y_ath MAE (↓) | 0.30676 | 0.30644 | Δ=-0.00032, P(改善)=0.7937 |
| Spearman IC (↑) | 0.0407 | 0.0445 | 排序相关性 |
| 机能滑坡 Drop AUROC (↑) | 0.5078 | 0.5082 | 风险识别力 |
| 80% Conformal 实际覆盖率 | 0.8021 | 0.8045 | 生理单调性=`True`, 域门禁=`NO_PROMOTE` |

### 2.3 特征分层消融审计（Tier 1 硬因果 vs Tier 1+2 结构残差 vs Tier 1+2+3 全量）

| 特征层级配置 | 有效特征数 | Outer-OOS RPS (↓) | Outer-OOS NPxG MAE (↓) | ΔRPS vs Tier 1 | ΔMAE vs Tier 1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tier_1_hard_causal` | 17 | 0.20699 | 0.6334 | 0.0 | 0.0 |
| `tier_1_2_structural` | 38 | 0.20531 | 0.6249 | -0.00168 | -0.0085 |
| `tier_1_2_3_full` | 41 | 0.20569 | 0.6291 | -0.0013 | -0.0043 |

- **保留特征组（Retained）**：`baseline_eb, schedule_fatigue, availability_personnel_gap, home_away_venue_splits, half_momentum_quality, squad_market_value_gap, weather_climate`
- **剪枝/未填充特征组（Pruned / Unpopulated）**：`tactical_1d_residual, referee_penalty_strictness, gk_and_finishing_quality`

### 2.4 模型结构策略对比（严格 Outer-OOS）

| 模型策略 | 样本 N | Mean RPS (↓) | LogLoss (↓) | NPxG MAE (↓) |
| :--- | ---: | ---: | ---: | ---: |
| `S0_v32_static_venue` | 82 | 0.2068 | 0.9464 | 0.6234 |
| `S1_v5_dynamic_splits_rich_residual` | 82 | 0.20719 | 0.94848 | 0.6209 |
| `S2_v5_ewma_recency_weighted` | 82 | 0.20694 | 0.94838 | 0.6191 |

- **最优 OOS 策略**：`S0_v32_static_venue` | **推荐投产策略**：`S0_v32_static_venue`（显著性改善=`False`）

### 2.5 市场隐含赔率外部校准基线（Benchmark-Only，严禁入模）

- 暂无历史已完赛盘口重合样本（reason=`no_populated_historical_pre_odds`），赔率字段仅作独立校准基准、绝不进入模型训练特征。

## 3. 逐引擎参数 Diff 明细

| 引擎域 | 参数名 | Champion | Challenger | 是否晋级生效 |
| :--- | :--- | ---: | ---: | :--- |
| `engine1_prior` | `bayesian_k` | `5` | `6` | HELD (未过显著性) |
| `engine1_prior` | `league_prior_npxg` | `1.32` | `1.63568` | HELD (未过显著性) |
| `engine1_prior` | `league_prior_npxga` | `1.32` | `1.64301` | HELD (未过显著性) |
| `engine2_ml_readiness` | `eb_intercept_k` | `20.0` | `17.31518` | HELD (未过显著性) |
| `engine2_ml_readiness` | `eb_slope_k` | `16.0` | `15.47018` | HELD (未过显著性) |
| `engine2_ml_readiness` | `gbm_l2_reg` | `6.0` | `13.12116` | HELD (未过显著性) |
| `engine2_ml_readiness` | `gbm_learning_rate` | `0.04` | `0.02393` | HELD (未过显著性) |
| `engine2_ml_readiness` | `gbm_max_iter` | `80` | `70` | HELD (未过显著性) |
| `engine2_ml_readiness` | `gbm_min_samples_leaf` | `30` | `40` | HELD (未过显著性) |
| `engine2_ml_readiness` | `m3_ridge_weight` | `0.5` | `0.32551` | HELD (未过显著性) |
| `engine2_ml_readiness` | `ridge_alpha_outfield` | `30.0` | `56.5164` | HELD (未过显著性) |
| `engine2_schedule_mod` | `ample_rest_144h_delta` | `0.02` | `0.02578` | HELD (未过显著性) |
| `engine2_schedule_mod` | `prev_et_delta` | `-0.06` | `-0.04436` | HELD (未过显著性) |
| `engine2_schedule_mod` | `prev_low_poss_delta` | `-0.04` | `-0.0473` | HELD (未过显著性) |
| `engine2_schedule_mod` | `prev_red_delta` | `-0.04` | `-0.08821` | HELD (未过显著性) |
| `engine2_schedule_mod` | `rest_diff_cap` | `0.05` | `0.02919` | HELD (未过显著性) |
| `engine2_schedule_mod` | `rest_diff_divisor` | `120.0` | `154.6159` | HELD (未过显著性) |
| `engine2_schedule_mod` | `short_rest_72h_delta` | `-0.06` | `-0.03385` | HELD (未过显著性) |
| `engine3_tactical` | `eb_k_shrink` | `8.0` | `20.2809` | HELD (未过显著性) |
| `engine3_tactical` | `venue_residual_att` | `0.08` | `0.03943` | HELD (未过显著性) |
| `engine3_tactical` | `venue_residual_def` | `0.08` | `0.12965` | HELD (未过显著性) |
| `engine_simulation` | `dixon_coles_rho` | `-0.06` | `0.0199` | HELD (未过显著性) |
| `engine_simulation` | `finishing_shrink` | `0.35` | `0.44986` | HELD (未过显著性) |
| `engine_simulation` | `gk_shot_stopping_shrink` | `0.25` | `0.32285` | HELD (未过显著性) |
| `engine_simulation` | `penalty_rate_against` | `0.11` | `0.05964` | HELD (未过显著性) |
| `engine_simulation` | `penalty_rate_for` | `0.11` | `0.21105` | HELD (未过显著性) |
| `engine_simulation` | `prob_temperature` | `1.0` | `0.78229` | HELD (未过显著性) |
| `engine_simulation` | `venue_att_shift` | `0.08` | `0.03943` | HELD (未过显著性) |
| `engine_simulation` | `venue_def_shift` | `0.08` | `0.12965` | HELD (未过显著性) |

## 4. 契约兼容性预检（Compatibility Gate）

- **门禁状态**：`PASS` | **最高变更等级**：`L0_PARAM` | **需人工确认**：`False`

## 5. 应用侧四维独立验收记分卡（赛前报告 + 赛后复盘）

| 独立验收维度 | 结果 | 得分 | 通过检查数 | 核心观测 / 失败项 |
| :--- | :--- | ---: | ---: | :--- |
| `accuracy` | **PASS** | 100.0 | 7/7 | 全部门禁通过 |
| `report_quality` | **PASS** | 100.0 | 40/40 | 全部门禁通过 |
| `performance` | **PASS** | 100.0 | 5/5 | 全部门禁通过 |
| `architecture_stability` | **PASS** | 100.0 | 3/3 | 全部门禁通过 |

### 5.1 V5.0 伤停真值隔离、首发槽位与双向数据完备性门禁审计

- **执行模式**：`LIVE_STRICT`
- **官方有效伤停/缺阵池人数**：`7` 人 | **伤员误入预计首发数**：`0` | **伤员误标健康90m数**：`0`
- **预计首发槽位完整性**：`11` 人（门将 `1` 人）
- **下轮对手双向数据完备性**：对手=`Sunderland`，有效近期场次=`8` 场，对手主帅画像可用=`True`
- **主队全赛事完赛漏采场次**：`0` 场 | **What-If 真实轮休目标**：`['Alphadjo Cissè', 'Omari Hutchinson']`

### 5.2 标杆场次应用侧报告 Diff（赛前报告 & 赛后复盘）

```json
[
  {
    "report_type": "pre_match_preview",
    "opponent": "Sunderland",
    "champion_win_pct": 46.0,
    "candidate_win_pct": 52.7,
    "delta_win_pct": 6.7,
    "champion_exp_npxg_for": 1.41,
    "candidate_exp_npxg_for": 1.24,
    "champion_exp_npxg_against": 1.0,
    "candidate_exp_npxg_against": 0.78,
    "champion_top_score": "1-1",
    "candidate_top_score": "1-0"
  },
  {
    "report_type": "post_match_review",
    "match_id": 5749770,
    "opponent": "Parma",
    "score": "1-0",
    "champion_adjusted_net_npxg": -0.08,
    "candidate_adjusted_net_npxg": -0.07,
    "champion_actual_npxg": "1.5-0.61",
    "candidate_actual_npxg": "1.5-0.61"
  }
]
```
