from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Tuple

from src.app.services.acceptance_service import run_four_pillar_acceptance
from src.app.services.analysis_service import run_full_analysis, run_match_briefing
from src.app.services.compatibility_service import (
    format_breaking_change_approval_notice,
    run_compatibility_check,
)
from src.common.config import resolve_or_build_team_config
from src.common.logging_setup import get_logger
from src.common.paths import (
    get_corpus_db_path,
    get_master_lake_db_path,
    get_optimization_output_dir,
    get_optuna_storage_path,
    get_params_write_dir,
    get_project_root,
    get_team_db_path,
)
from src.contracts.intent_protocol import (
    AcquisitionSpec,
    DataRequirement,
    ExecutionMode,
    ModelIterationSpec,
    ReportSpec,
)
from src.contracts.param_protocol import (
    AcceptanceScorecard,
    CompatibilityReport,
    DatasetScopeSpec,
    OptimizationRequest,
    ParamPack,
)
from src.engine.facade import QuantEngineFacade, get_param_registry, get_param_store
from src.ingestion.acquisition_planner import (
    execute_acquisition_spec,
    resolve_and_fulfill_requirements,
    resolve_league_identifier,
    sync_primary_team_all_comps_and_availability,
)
from src.ingestion.sync_service import sync_league_season_to_lake
from src.storage.cache_store import FeatureCacheStore, TrainingSetCacheStore
from src.storage.duckdb_client import DuckDBClient
from src.storage.repositories import StorageFacade

logger = get_logger("app.services.optimization")


def resolve_league_spec(
    league: Optional[str],
    cfg: Dict[str, Any],
    lake_db_path: Optional[Path] = None,
) -> Tuple[int, str]:
    """Dynamically resolve league ID & slug via Master Lakehouse master dimensions, numeric ID, or slug hints."""
    if not league:
        lid_cfg = int(cfg.get("fotmob_league_id") or 0)
        lslug_cfg = str(cfg.get("fotmob_league_slug") or "").strip()
        if lid_cfg > 0:
            return lid_cfg, lslug_cfg or f"league-{lid_cfg}"
        raise ValueError("No league identifier specified and team config lacks fotmob_league_id.")
    lid, lslug = resolve_league_identifier(league, lake_db_path=lake_db_path)
    if lid > 0:
        return lid, lslug
    raise ValueError(
        f"Unknown league identifier '{league}'. Pass a numeric FotMob league ID (e.g. '47', '55') or a known league slug."
    )


def verify_lake_training_integrity(
    lake_conn,
    league_id: int,
    competition_only: bool = True,
    min_matches: int = 20,
) -> Dict[str, Any]:
    """Verify training data quality in Master Historical Lake before Optuna optimization."""
    store = StorageFacade(lake_conn)
    ctx = store.matches.get_all_valid_contexts(competition_id=league_id if competition_only else None)
    summary = store.lake.summary()
    issues: List[str] = []
    n_unique = int(ctx["match_id"].nunique()) if not ctx.empty else 0
    if n_unique < int(min_matches):
        issues.append(f"有效完赛场次不足: {n_unique} < {min_matches}")
    if not ctx.empty:
        for col in ("xg_for", "npxg_for", "def_actions_for"):
            if col in ctx.columns and (ctx[col] > 0).mean() < 0.5:
                issues.append(f"训练语料字段 {col} 非零覆盖率 < 50%")
    if summary.get("player_match_rows", 0) == 0:
        issues.append("长期历史库缺少球员单场出场记录")
    return {
        "STATUS": "PASS" if not issues else "FAIL",
        "valid_unique_matches": n_unique,
        "lake_summary": summary,
        "issues": issues,
    }


def render_optimization_markdown_report(result: Dict[str, Any]) -> str:
    """Render broadcaster/engineer-grade Chinese Markdown report for PR body or no-PR diagnosis."""
    cal = result.get("calibration") or {}
    ev = cal.get("evaluation") or {}
    eval_proto = str(ev.get("evaluation_protocol") or "strict_nested_purged_walk_forward")
    m_dom = ev.get("match_domain") or {}
    p_dom = ev.get("player_domain") or {}
    m_b, m_c = m_dom.get("champion") or {}, m_dom.get("candidate") or {}
    m_ff = m_dom.get("full_fit_diagnostic") or {}
    p_b, p_c = p_dom.get("champion") or {}, p_dom.get("candidate") or {}
    feat_ab = ev.get("feature_ablation") or {}
    strat_cmp = ev.get("strategy_comparison") or {}
    mkt_bench = ev.get("market_odds_benchmark") or {}
    acc = result.get("acceptance") or {}
    compat = result.get("compatibility") or {}
    sync_info = result.get("data_sync") or {}
    pr_info = result.get("pr_delivery") or {}

    decision = result.get("decision", "UNKNOWN")
    opt_gap = None
    if isinstance(m_c.get("mean_rps"), (int, float)) and isinstance(m_ff.get("mean_rps"), (int, float)):
        opt_gap = round(float(m_c["mean_rps"]) - float(m_ff["mean_rps"]), 5)

    lines = [
        f"# V6.0 机器学习/强化学习参数优化、特征消融与四维独立验收报告（`{result.get('run_id')}`）",
        "",
        f"- **最终决策**：`{decision}`",
        f"- **评估协议**：`{eval_proto}`（嵌套外层严格样本外验证，防超参泄漏）",
        f"- **是否发起 PR**：`{'是 (' + str(pr_info.get('pr_url')) + ')' if pr_info.get('pr_created') else '否（维持当前 Champion，仅落盘诊断报告）'}`",
        f"- **优化指令**：{result.get('instruction') or '全引擎分层 Optuna 参数校准 + 双范式离线 RL + 特征/策略评估'}",
        f"- **参数生效域**：`{result.get('param_scope')}`（4 级继承：联赛级优先 + 全局兜底）",
        f"- **晋级引擎列表**：`{', '.join(cal.get('promoted_engines') or []) or '无（未达显著性门槛或未通过验收）'}`",
        "",
        "## 1. 长期历史数据库（Master Lakehouse）数据溯源与复用账本",
        "",
        "| 维度 | 数值 |",
        "| :--- | :--- |",
        f"| 长期主库路径 | `{sync_info.get('lake_db', 'N/A')}` |",
        f"| 联赛 / 覆盖口径 | `{sync_info.get('league_slug')}` (ID={sync_info.get('league_id')}, competition_only={sync_info.get('competition_only')}, season_only={sync_info.get('season_only')}) |",
        f"| 覆盖球队数 / 目标完赛场次 | `{sync_info.get('teams_found', 0)}` 队 / `{sync_info.get('target_matches', 0)}` 场 |",
        f"| 长期库直接复用 / L1 离线解析 / 本次增量爬取 | `{sync_info.get('reused_from_lake', 0)}` / `{sync_info.get('hydrated_from_raw', 0)}` / `{sync_info.get('fetched_new_network', 0)}` |",
        f"| 长期库沉淀实体（球员 / 教练 / 执教履历 / 射门 / 半场势头 / 时间线事件 / 光学追踪 / 赔率基线） | `{(sync_info.get('lake_summary') or {}).get('players_master', 0)}` / `{(sync_info.get('lake_summary') or {}).get('coaches_master', 0)}` / `{(sync_info.get('lake_summary') or {}).get('coach_tenures', 0)}` / `{(sync_info.get('lake_summary') or {}).get('shot_events', 0)}` / `{(sync_info.get('lake_summary') or {}).get('half_stats_rows', 0)}` / `{(sync_info.get('lake_summary') or {}).get('timeline_event_rows', 0)}` / `{(sync_info.get('lake_summary') or {}).get('optical_tracking_rows', 0)}` / `{(sync_info.get('lake_summary') or {}).get('pre_odds_rows', 0)}` |",
        f"| 语料内容指纹 | `{cal.get('corpus_fingerprint', 'N/A')}` |",
        "",
        "## 2. Optuna 嵌套 Walk-Forward 精度、特征消融与模型策略对比",
        "",
        "### 2.1 赛前期望与比分概率域（Strict Nested Outer-OOS: Champion vs Challenger）",
        "",
        "| 指标 | Champion（当前基线） | Challenger（嵌套 OOS） | Full-Fit 诊断（非门禁） | 统计显著性与门禁 |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| 评估场次 N | {m_b.get('n', 0)} | {m_c.get('n', 0)} | {m_ff.get('n', '-')} | `{eval_proto}` |",
        f"| 3-way RPS (↓) | {m_b.get('mean_rps')} | {m_c.get('mean_rps')} | {m_ff.get('mean_rps', '-')} | Δ={((m_dom.get('bootstrap_rps') or {}).get('mean_delta'))}, 90%CI=[{((m_dom.get('bootstrap_rps') or {}).get('ci90_low'))}, {((m_dom.get('bootstrap_rps') or {}).get('ci90_high'))}], P(改善)={((m_dom.get('bootstrap_rps') or {}).get('prob_improved'))}, 乐观偏差Gap={opt_gap} |",
        f"| Multiclass LogLoss (↓) | {m_b.get('mean_logloss')} | {m_c.get('mean_logloss')} | {m_ff.get('mean_logloss', '-')} | 概率尖锐度 |",
        f"| 3-way Brier (↓) | {m_b.get('mean_brier')} | {m_c.get('mean_brier')} | {m_ff.get('mean_brier', '-')} | 综合概率误差 |",
        f"| 主胜 ECE 校准误差 (↓) | {m_b.get('ece_home_win')} | {m_c.get('ece_home_win')} | {m_ff.get('ece_home_win', '-')} | 概率校准度 |",
        f"| NPxG MAE (↓) | {m_b.get('npxg_mae')} | {m_c.get('npxg_mae')} | {m_ff.get('npxg_mae', '-')} | Δ={((m_dom.get('bootstrap_npxg_mae') or {}).get('mean_delta'))} |",
        f"| 总进球预测偏差 Bias | {m_b.get('total_goals_bias')} | {m_c.get('total_goals_bias')} | {m_ff.get('total_goals_bias', '-')} | 接近 0 为优 |",
        f"| 切片非退化检查 | - | - | - | `{'PASS' if (m_dom.get('slice_non_degradation') or {}).get('passed') else 'FAIL'}` (域门禁: `{'PASS' if m_dom.get('domain_gate_passed') else 'NO_PROMOTE'}`) |",
        "",
        "### 2.2 球员体能 ML 域（Engine 2.5）",
        "",
        "| 指标 | Champion | Challenger | 门禁说明 |",
        "| :--- | ---: | ---: | :--- |",
        f"| 球员外场样本 N | {p_b.get('n', 0)} | {p_c.get('n', 0)} | 严格 Purged Walk-Forward |",
        f"| y_ath MAE (↓) | {p_b.get('mae')} | {p_c.get('mae')} | Δ={((p_dom.get('bootstrap_mae') or {}).get('mean_delta'))}, P(改善)={((p_dom.get('bootstrap_mae') or {}).get('prob_improved'))} |",
        f"| Spearman IC (↑) | {p_b.get('spearman_ic')} | {p_c.get('spearman_ic')} | 排序相关性 |",
        f"| 机能滑坡 Drop AUROC (↑) | {p_b.get('drop_auroc')} | {p_c.get('drop_auroc')} | 风险识别力 |",
        f"| 80% Conformal 实际覆盖率 | {p_b.get('conformal_80_coverage')} | {p_c.get('conformal_80_coverage')} | 生理单调性=`{p_dom.get('physiological_monotone_ok')}`, 域门禁=`{'PASS' if p_dom.get('domain_gate_passed') else 'NO_PROMOTE'}` |",
        "",
    ]

    # Section 2.3: Feature Tier Ablation
    if feat_ab.get("available"):
        lines.extend(
            [
                "### 2.3 特征分层消融审计（Tier 1 硬因果 vs Tier 1+2 结构残差 vs Tier 1+2+3 全量）",
                "",
                "| 特征层级配置 | 有效特征数 | Outer-OOS RPS (↓) | Outer-OOS NPxG MAE (↓) | ΔRPS vs Tier 1 | ΔMAE vs Tier 1 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for tk, tv in (feat_ab.get("tier_comparison") or {}).items():
            lines.append(
                f"| `{tk}` | {tv.get('active_feature_count', 0)} | {tv.get('mean_rps')} | {tv.get('npxg_mae')} | {tv.get('delta_rps_vs_tier1', 0.0)} | {tv.get('delta_npxg_mae_vs_tier1', 0.0)} |"
            )
        lines.extend(
            [
                "",
                f"- **保留特征组（Retained）**：`{', '.join(feat_ab.get('retained_groups') or []) or '无'}`",
                f"- **剪枝/未填充特征组（Pruned / Unpopulated）**：`{', '.join(feat_ab.get('pruned_groups') or []) or '无'}`",
                "",
            ]
        )

    # Section 2.4: Model Strategy Comparison
    if strat_cmp.get("available"):
        lines.extend(
            [
                "### 2.4 模型结构策略对比（严格 Outer-OOS）",
                "",
                "| 模型策略 | 样本 N | Mean RPS (↓) | LogLoss (↓) | NPxG MAE (↓) |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for sk, sv in (strat_cmp.get("strategies") or {}).items():
            lines.append(
                f"| `{sk}` | {sv.get('n', 0)} | {sv.get('mean_rps')} | {sv.get('mean_logloss')} | {sv.get('npxg_mae')} |"
            )
        b_vs = strat_cmp.get("bootstrap_best_vs_s0") or {}
        lines.extend(
            [
                "",
                f"- **最优 OOS 策略**：`{strat_cmp.get('best_oos_strategy')}` | **推荐投产策略**：`{strat_cmp.get('recommended_strategy')}`（显著性改善=`{b_vs.get('statistically_significant', False)}`）",
                "",
            ]
        )

    # Section 2.5: Market Implied Odds Benchmark (Benchmark-Only)
    lines.append("### 2.5 市场隐含赔率外部校准基线（Benchmark-Only，严禁入模）")
    lines.append("")
    if mkt_bench.get("available"):
        lines.append(
            f"- 历史赔率重合样本 `N={mkt_bench.get('matched_odds_matches')}` 场：模型 RPS=`{mkt_bench.get('model_mean_rps')}` vs 市场去水赔率 RPS=`{mkt_bench.get('market_mean_rps')}`（差距 Gap=`{mkt_bench.get('rps_gap_vs_market'):+}`）"
        )
    else:
        lines.append(f"- 暂无历史已完赛盘口重合样本（reason=`{mkt_bench.get('reason', 'N/A')}`），赔率字段仅作独立校准基准、绝不进入模型训练特征。")
    lines.append("")

    # Section 2.6: Stage D Player Context & Multi-Dim Radar Calibration Domain
    ctx_dom = ev.get("player_context_domain") or {}
    if ctx_dom.get("available"):
        c_b = ctx_dom.get("champion") or {}
        c_c = ctx_dom.get("candidate") or {}
        c_boot = ctx_dom.get("bootstrap_composite") or {}
        c_sl = ctx_dom.get("slice_non_degradation") or {}
        c_meta = ctx_dom.get("stage_meta") or ((cal.get("stages") or {}).get("stage_d") or {}).get("stage_meta") or {}
        lines.extend(
            [
                "### 2.6 Stage D 球员场景化上下文期望与多维雷达校准域（`engine_player_context`）",
                "",
                "| 指标 | Champion（当前基线） | Challenger（嵌套 OOS） | 统计显著性与门禁说明 |",
                "| :--- | ---: | ---: | :--- |",
                f"| 评估球员出场样本 N | {c_b.get('rows', 0)} | {c_c.get('rows', 0)} | `{ctx_dom.get('evaluation_protocol')}` |",
                f"| 多任务综合损失 Composite Loss (↓) | {c_b.get('mean_composite_loss')} | {c_c.get('mean_composite_loss')} | Δ={c_boot.get('mean_delta')}, 90%CI=[{c_boot.get('ci90_low')}, {c_boot.get('ci90_high')}], P(改善)={c_boot.get('prob_improved')} |",
                f"| 评分期望 MAE (↓) | {c_b.get('rating_mae')} | {c_c.get('rating_mae')} | 全场评分校准精度（红牌豁免压缩） |",
                f"| 领先2+球短时替补(<30m) 评分 MAE (↓) | {c_b.get('sub_under30_lead2_rating_mae')} (N={c_b.get('sub_under30_lead2_n', 0)}) | {c_c.get('sub_under30_lead2_rating_mae')} (N={c_c.get('sub_under30_lead2_n', 0)}) | 关键场景保真切片 |",
                f"| 进攻 / 推进 / 防守 泊松偏差 (↓) | {c_b.get('mean_att_dev')} / {c_b.get('mean_prog_dev')} / {c_b.get('mean_def_dev')} | {c_c.get('mean_att_dev')} / {c_c.get('mean_prog_dev')} / {c_c.get('mean_def_dev')} | 多维雷达上下文乘数 |",
                f"| 跑动强度战术基线损失 Effort Loss (↓) | {c_b.get('mean_effort_loss')} | {c_c.get('mean_effort_loss')} | 纯战术跑动期望（零 ATL/ACWR） |",
                f"| 密赛样本占比 / 留力先验锁 / 切片非退化 | - | - | congested={c_meta.get('congested_share')}, locked={c_meta.get('conservation_locked_to_prior')}, 切片=`{'PASS' if c_sl.get('passed') else 'FAIL'}`, 域门禁=`{'PASS' if ctx_dom.get('domain_gate_passed') else 'NO_PROMOTE'}` |",
                "",
            ]
        )

    # Section 2.7: Stage E Dual-Paradigm Offline RL Physical Policy Domain
    rl_dom = ev.get("physical_rl_domain") or {}
    if rl_dom.get("available"):
        ope = rl_dom.get("ope_summary") or {}
        sup = rl_dom.get("support_diagnostics") or {}
        b_mb = rl_dom.get("bootstrap_mbdp_vs_full") or {}
        b_pv = rl_dom.get("bootstrap_pevi_vs_full") or {}
        mb_vg = b_mb.get("mean_value_gain", (round(-float(b_mb["mean_delta"]), 5) if b_mb.get("mean_delta") is not None else None))
        pv_vg = b_pv.get("mean_value_gain", (round(-float(b_pv["mean_delta"]), 5) if b_pv.get("mean_delta") is not None else None))
        lines.extend(
            [
                "### 2.7 Stage E 双范式离线强化学习体能策略域（`engine2_physical_rl`）",
                "",
                "| 维度 / 策略 | 评估数值 | 门禁与诊断说明 |",
                "| :--- | :--- | :--- |",
                f"| 投产策略模式 (`policy_mode`) | `{rl_dom.get('policy_mode')}` | 域门禁=`{'PASS' if rl_dom.get('domain_gate_passed') else 'FALLBACK_OR_HOLD'}` |",
                f"| 主范式 Banister-MDP FQE-SN-DR (↑) | `{ope.get('mb_v_sndr')}` (ESS=`{ope.get('mb_ess_total')}`) | vs 全勤基线 `{ope.get('always_full_v_sndr')}`: ΔV={mb_vg}, P(胜出)={b_mb.get('prob_improved')}, 显著={b_mb.get('statistically_significant')} |",
                f"| 挑战范式 PEVI-FQI FQE-SN-DR (↑) | `{ope.get('pevi_v_sndr')}` (ESS=`{ope.get('pevi_ess_total')}`) | vs 全勤基线 `{ope.get('always_full_v_sndr')}`: ΔV={pv_vg}, P(胜出)={b_pv.get('prob_improved')}, 显著={b_pv.get('statistically_significant')} |",
                f"| 无奖励预测验证：跑动期望 OOS MAE (↓) | `{ope.get('effort_oos_mae')}` vs 基线 `{ope.get('effort_baseline_mae')}` | 严格因果赛前特征（不含终场比分/节奏），独立于奖励权重 |",
                f"| 无奖励预测验证：伤停/崩盘风险 AUROC (↑) | 全量 `{ope.get('collapse_or_injury_auroc')}` ｜ 出场≥30m `{ope.get('played_30m_collapse_or_injury_auroc')}` ｜ 纯新伤 `{ope.get('new_injury_only_auroc')}` | 单调逻辑回归风险模型（含出场曝光控制校验） |",
                f"| MDP 状态转移支持度与终态伤停 | 有效转移 `{sup.get('total_rows', 0)}` / 全量 `{sup.get('raw_total_rows', sup.get('total_rows', 0))}` 条 ｜ 新发伤停：全量 `{sup.get('raw_new_injury_onsets', sup.get('new_injury_onsets', 0))}` 例 / 有效转移 `{sup.get('new_injury_onsets', 0)}` 例（终态 `done=1`: `{sup.get('terminal_injury_rows_done1', 0)}`） | 高疲劳(`ATL≥90`)样本 `{sup.get('high_atl_90_plus_rows', 0)}` 条: `{sup.get('high_atl_action_counts')}` |",
                "",
            ]
        )

    lines.extend(["## 3. 逐引擎参数 Diff 明细", ""])

    pdiffs = cal.get("param_diffs") or {}
    if not pdiffs:
        lines.append("> 所有目标引擎候选参数与现网 Champion 一致（无参数变化）。")
    else:
        lines.extend(
            [
                "| 引擎域 | 参数名 | Champion | Challenger | 是否晋级生效 |",
                "| :--- | :--- | ---: | ---: | :--- |",
            ]
        )
        promoted_set = set(cal.get("promoted_engines") or [])
        for eid, dmap in sorted(pdiffs.items()):
            tag = "PROMOTED" if eid in promoted_set else "HELD (未过显著性)"
            for pname, pv in sorted(dmap.items()):
                lines.append(f"| `{eid}` | `{pname}` | `{pv.get('champion')}` | `{pv.get('candidate')}` | {tag} |")

    lines.extend(
        [
            "",
            "## 4. 契约兼容性预检（Compatibility Gate）",
            "",
            f"- **门禁状态**：`{compat.get('status')}` | **最高变更等级**：`{compat.get('max_level')}` | **需人工确认**：`{compat.get('requires_user_confirmation')}`",
            "",
            "## 5. 应用侧四维独立验收记分卡（赛前报告 + 赛后复盘）",
            "",
            "| 独立验收维度 | 结果 | 得分 | 通过检查数 | 核心观测 / 失败项 |",
            "| :--- | :--- | ---: | ---: | :--- |",
        ]
    )

    pillars = (acc.get("pillars") or {}) if isinstance(acc, dict) else {}
    for pname in ("accuracy", "report_quality", "performance", "architecture_stability"):
        pr = pillars.get(pname)
        if not pr:
            continue
        verdict = "PASS" if pr.get("passed") else "FAIL"
        detail = "; ".join(pr.get("failures") or []) or "; ".join(pr.get("warnings") or []) or "全部门禁通过"
        lines.append(
            f"| `{pname}` | **{verdict}** | {pr.get('score')} | {pr.get('checks_passed')}/{pr.get('checks_total')} | {detail} |"
        )

    rq_metrics = (pillars.get("report_quality") or {}).get("metrics") or {}
    aud = rq_metrics.get("integrity_audit") or {}
    if aud:
        lines.extend(
            [
                "",
                "### 5.1 V5.0 伤停真值隔离、首发槽位与双向数据完备性门禁审计",
                "",
                f"- **执行模式**：`{rq_metrics.get('execution_mode', 'N/A')}`",
                f"- **官方有效伤停/缺阵池人数**：`{aud.get('effective_unavailable_count', 0)}` 人 | **伤员误入预计首发数**：`{len(aud.get('injured_in_projected_xi') or [])}` | **伤员误标健康90m数**：`{len(aud.get('injured_marked_green') or [])}`",
                f"- **预计首发槽位完整性**：`{aud.get('projected_xi_count', 0)}` 人（门将 `{aud.get('projected_xi_gk_count', 0)}` 人）",
                f"- **下轮对手双向数据完备性**：对手=`{aud.get('opponent_name', 'N/A')}`，有效近期场次=`{aud.get('opponent_matches_analyzed', 0)}` 场，对手主帅画像可用=`{aud.get('opponent_coach_available', False)}`",
                f"- **主队全赛事完赛漏采场次**：`{aud.get('missing_official_team_matches', 0)}` 场 | **What-If 真实轮休目标**：`{aud.get('whatif_rest_targets')}`",
            ]
        )

    gdiffs = acc.get("golden_report_diffs") or []
    if gdiffs:
        lines.extend(
            [
                "",
                "### 5.2 标杆场次应用侧报告 Diff（赛前报告 & 赛后复盘）",
                "",
                "```json",
                json.dumps(gdiffs, ensure_ascii=False, indent=2),
                "```",
            ]
        )

    return "\n".join(lines) + "\n"


def _publish_param_packs_pr(
    run_id: str,
    param_scope: str,
    promoted_engines: List[str],
    candidate_packs: Dict[str, Dict[str, Any]],
    report_md: str,
    report_md_path: Path,
    base_branch: str = "main",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """
    Create an isolated git branch, write ONLY promoted L0 ParamPack artifacts + manifest + report,
    commit, push, and invoke `gh pr create`. Never pushes directly to `main`.
    """
    repo_root = get_project_root()
    pstore = get_param_store(params_dir=get_params_write_dir())
    branch_name = f"ml-opt/{param_scope.replace(':', '-')}/{run_id}"

    if dry_run:
        return {
            "pr_created": False,
            "dry_run": True,
            "branch": branch_name,
            "would_write_engines": promoted_engines,
            "reason": "dry_run enabled",
        }

    def _git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=check,
        )

    # Record original branch to avoid leaving dirty state on error
    orig_branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    written_files: List[Path] = []
    try:
        _git("checkout", "-b", branch_name)
        for eid in promoted_engines:
            pack_dict = candidate_packs[eid]
            pack = ParamPack.from_dict(pack_dict)
            fp = pstore.save_and_activate_pack(pack, activate=True)
            written_files.append(fp)
        manifest_fp = pstore.manifest_path()
        if manifest_fp.exists():
            written_files.append(manifest_fp)

        rel_paths = [str(p.relative_to(repo_root)) for p in written_files if p.is_relative_to(repo_root)]
        _git("add", *rel_paths)
        commit_msg = f"chore(params): optuna calibration for {param_scope} ({', '.join(promoted_engines)})"
        _git("commit", "-m", commit_msg)
        push_res = _git("push", "-u", "origin", branch_name, check=False)
        if push_res.returncode != 0:
            return {
                "pr_created": False,
                "branch": branch_name,
                "local_branch_ready": True,
                "error": f"git push failed: {push_res.stderr.strip()}",
            }

        pr_title = f"[ML Calibration] {param_scope}: optimize {', '.join(promoted_engines)}"
        pr_body_file = report_md_path
        pr_res = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--base",
                base_branch,
                "--head",
                branch_name,
                "--title",
                pr_title,
                "--body-file",
                str(pr_body_file),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if pr_res.returncode != 0:
            return {
                "pr_created": False,
                "branch": branch_name,
                "pushed": True,
                "error": f"gh pr create failed: {pr_res.stderr.strip()}",
            }
        return {
            "pr_created": True,
            "branch": branch_name,
            "pr_url": pr_res.stdout.strip(),
            "written_files": rel_paths,
        }
    except Exception as e:
        return {
            "pr_created": False,
            "branch": branch_name,
            "error": str(e),
        }
    finally:
        cur_branch = _git("rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
        if orig_branch and cur_branch and cur_branch != orig_branch:
            _git("checkout", orig_branch, check=False)


def run_autonomous_optimization_workflow(
    cfg: Dict[str, Any],
    league: Optional[str] = None,
    teams_limit: int = 20,
    matches_per_team: Optional[int] = None,
    competition_only: bool = True,
    season_only: bool = True,
    target_engines: Optional[List[str]] = None,
    param_scope: Optional[str] = None,
    n_trials: int = 40,
    n_outer_folds: int = 5,
    embargo_days: int = 3,
    random_seed: int = 42,
    allow_network: bool = True,
    create_pr: bool = False,
    dry_run: bool = False,
    apply_local: bool = False,
    instruction: str = "",
    lake_db_path: Optional[Path] = None,
    team_db_path: Optional[Path] = None,
    corpus_db_path: Optional[Path] = None,
    params_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    persistent_optuna: bool = True,
    min_rps_improvement: float = 0.002,
    min_ml_mae_improvement: float = 0.005,
    raw_store=None,
    execution_mode: Optional[ExecutionMode | str] = None,
    feature_tiers: Tuple[int, ...] = (1, 2, 3),
    enable_nested_cv: bool = True,
    enable_market_benchmark: bool = True,
    iteration_mode: str = "full_evolution",
) -> Dict[str, Any]:
    """
    End-to-End V5.0 Autonomous ML Optimization Control Plane:
      1) Read-Through / Write-Through ingestion into persistent Master Historical Lakehouse
         (+ primary team all-comps & multi-source availability refresh in LIVE_STRICT)
      2) Lake data integrity verification gate
      3) Engine 4 V5.0 Strict Nested Purged CV Optuna calibration + Feature Ablation + Strategy Comparison
      4) Pre-Flight Compatibility Gate (L0/L1/L2 — blocks L2 for explicit user approval)
      5) Four-Pillar Independent Application Acceptance (with LIVE_STRICT zero-false-green gates)
      6) PR Policy (Decision #2):
         - Promoted & 4/4 PASS & Compat PASS & create_pr -> create branch + commit ParamPacks + `gh pr create`
         - Otherwise -> DO NOT create PR; persist full diagnostic report under `outputs/optimization/<run_id>/`
    """
    target_lake = Path(lake_db_path) if lake_db_path is not None else get_master_lake_db_path()
    lg_id, lg_slug = resolve_league_spec(league, cfg, lake_db_path=target_lake)
    eff_scope = param_scope or f"league:{lg_slug.replace('-', '_')}"
    preg = get_param_registry()
    raw_targets = [
        tok.strip()
        for item in (target_engines or [])
        for tok in str(item).split(",")
        if tok.strip()
    ]
    if not raw_targets or "all" in [t.lower() for t in raw_targets]:
        targets = tuple(preg.engine_ids())
    else:
        targets = tuple(raw_targets)

    if isinstance(execution_mode, ExecutionMode):
        eff_mode = execution_mode
    elif isinstance(execution_mode, str) and execution_mode.strip():
        eff_mode = ExecutionMode(execution_mode.strip().upper())
    elif (not allow_network) or (team_db_path is not None and lake_db_path is not None):
        eff_mode = ExecutionMode.OFFLINE_DETERMINISTIC
    else:
        eff_mode = ExecutionMode.LIVE_STRICT

    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"opt_{lg_slug.replace('-', '_')}_{run_ts}"
    opt_out_root = get_optimization_output_dir(out_dir) / run_id
    opt_out_root.mkdir(parents=True, exist_ok=True)

    target_corpus = Path(corpus_db_path) if corpus_db_path is not None else get_corpus_db_path(lg_slug, for_write=True)
    target_team_db = Path(team_db_path) if team_db_path is not None else get_team_db_path(cfg["team_key"], for_write=True)

    # Step 1: Long-term lake ingestion (reuses existing lake & L1 raw first!)
    logger.info(
        "[1/6] Syncing reusable Master Historical Lakehouse (league=%s, mode=%s, competition_only=%s, season_only=%s)...",
        lg_slug,
        eff_mode.value,
        competition_only,
        season_only,
    )
    sync_summary = sync_league_season_to_lake(
        cfg=cfg,
        league_id=lg_id,
        league_slug=lg_slug,
        teams_limit=teams_limit,
        matches_per_team=matches_per_team,
        competition_only=competition_only,
        season_only=season_only,
        allow_network=allow_network,
        lake_db_path=target_lake,
        corpus_db_path=target_corpus,
        mirror_to_corpus=True,
        mirror_to_team_db=True,
        team_db_path=target_team_db,
        raw_store=raw_store,
    )
    if eff_mode == ExecutionMode.LIVE_STRICT and cfg.get("fotmob_team_id"):
        primary_sync = sync_primary_team_all_comps_and_availability(
            cfg=cfg,
            allow_network=allow_network,
            include_tm_injuries=True,
            team_db_path=target_team_db,
            lake_db_path=target_lake,
            raw_store=raw_store,
        )
        sync_summary["primary_all_comps_sync"] = primary_sync

    # Step 2: Training data integrity verification
    logger.info("[2/6] Running lake data integrity gate...")
    with DuckDBClient(target_lake) as lake_db:
        verify_res = verify_lake_training_integrity(
            lake_db.conn,
            league_id=lg_id,
            competition_only=competition_only,
            min_matches=12,
        )
        if verify_res["STATUS"] != "PASS":
            out = {
                "run_id": run_id,
                "decision": "ABORTED_DATA_INTEGRITY_FAILED",
                "instruction": instruction,
                "param_scope": eff_scope,
                "execution_mode": eff_mode.value,
                "data_sync": sync_summary,
                "data_verify": verify_res,
                "pr_delivery": {"pr_created": False, "reason": "Data integrity gate failed"},
            }
            (opt_out_root / "optimization_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            return out

        # Step 3: Engine 4 Optuna hierarchical calibration via QuantEngineFacade
        logger.info("[3/6] Running Engine 4 V5.0 Strict Nested CV Optuna calibration (targets=%s, trials=%d)...", targets, n_trials)
        storage_url = f"sqlite:///{get_optuna_storage_path()}" if persistent_optuna else None
        req = OptimizationRequest(
            request_id=run_id,
            dataset_scope=DatasetScopeSpec(
                league_id=lg_id,
                league_slug=lg_slug,
                competition_only=competition_only,
                season_only=season_only,
                teams_limit=teams_limit,
                matches_per_team=matches_per_team,
                min_valid_matches=12,
            ),
            target_engines=targets,
            param_scope=eff_scope,
            n_trials_per_stage=int(n_trials),
            n_outer_folds=int(n_outer_folds),
            embargo_days=int(embargo_days),
            random_seed=int(random_seed),
            min_rps_improvement=float(min_rps_improvement),
            min_ml_mae_improvement=float(min_ml_mae_improvement),
            study_storage_url=storage_url,
            instruction_summary=instruction or f"Optuna calibration on {lg_slug} (comp_only={competition_only}, season_only={season_only})",
        )
        eff_cfg = dict(cfg)
        eff_cfg["fotmob_league_id"] = lg_id
        eff_cfg["fotmob_league_slug"] = lg_slug

        facade = QuantEngineFacade(
            lake_db.conn,
            eff_cfg,
            corpus_conn=lake_db.conn,
            use_cache=True,
            feature_cache=FeatureCacheStore(),
            params_dir=params_dir,
        )
        cal_res = facade.run_parameter_optimization(
            request=req,
            lake_conn=lake_db.conn,
            training_cache=TrainingSetCacheStore(),
            feature_tiers=feature_tiers,
            enable_nested_cv=enable_nested_cv,
            enable_market_benchmark=enable_market_benchmark,
            iteration_mode=iteration_mode,
        )

    # Step 4: Contract Compatibility Pre-Flight Gate
    logger.info("[4/6] Running Contract Compatibility Gate...")
    cand_overrides = cal_res.get("promoted_overrides") if cal_res.get("any_promoted") else cal_res.get("candidate_params")
    compat_rep: CompatibilityReport = run_compatibility_check(candidate_param_overrides=cand_overrides)

    if compat_rep.requires_user_confirmation:
        notice = format_breaking_change_approval_notice(compat_rep)
        (opt_out_root / "breaking_change_approval_notice.md").write_text(notice, encoding="utf-8")
        out = {
            "run_id": run_id,
            "decision": "BLOCKED_NEEDS_USER_APPROVAL",
            "instruction": instruction,
            "param_scope": eff_scope,
            "execution_mode": eff_mode.value,
            "data_sync": sync_summary,
            "data_verify": verify_res,
            "calibration": cal_res,
            "compatibility": compat_rep.to_dict(),
            "approval_notice_path": str(opt_out_root / "breaking_change_approval_notice.md"),
            "pr_delivery": {"pr_created": False, "reason": "Blocked by L2 breaking change gate"},
        }
        (opt_out_root / "optimization_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    # Step 5: Four-Pillar Independent Application Acceptance (Pre-Match Preview & Post-Match Review)
    logger.info("[5/6] Running Four-Pillar Independent Application Acceptance Suite (mode=%s)...", eff_mode.value)
    accept_scorecard: AcceptanceScorecard = run_four_pillar_acceptance(
        cfg=cfg,
        db_path=target_team_db if target_team_db.exists() else target_lake,
        corpus_db_path=target_lake,
        calibration_result=cal_res,
        candidate_overrides=cand_overrides,
        execution_mode=eff_mode,
        allow_network=allow_network,
    )

    # Step 6: Decision & Delivery (Decision #2: NO PR when non-significant or acceptance fails)
    any_promoted = bool(cal_res.get("any_promoted"))
    all_gates_ok = any_promoted and accept_scorecard.overall_passed and not compat_rep.requires_user_confirmation

    if all_gates_ok:
        decision = "PROMOTED_AND_ACCEPTED"
    elif not any_promoted:
        decision = "NO_PR_NO_SIGNIFICANT_IMPROVEMENT"
    else:
        decision = "NO_PR_ACCEPTANCE_FAILED"

    pr_delivery: Dict[str, Any] = {"pr_created": False, "reason": decision}
    result_payload: Dict[str, Any] = {
        "run_id": run_id,
        "generated_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        "decision": decision,
        "execution_mode": eff_mode.value,
        "instruction": instruction,
        "param_scope": eff_scope,
        "data_sync": sync_summary,
        "data_verify": verify_res,
        "calibration": cal_res,
        "compatibility": compat_rep.to_dict(),
        "acceptance": accept_scorecard.to_dict(),
        "pr_delivery": pr_delivery,
        "report_dir": str(opt_out_root),
    }

    report_md = render_optimization_markdown_report(result_payload)
    md_path = opt_out_root / "optimization_report.md"
    json_path = opt_out_root / "optimization_report.json"
    md_path.write_text(report_md, encoding="utf-8")

    if all_gates_ok and create_pr:
        logger.info("[6/6] Gates PASSED -> creating isolated PR branch and submitting PR...")
        pr_delivery = _publish_param_packs_pr(
            run_id=run_id,
            param_scope=eff_scope,
            promoted_engines=list(cal_res.get("promoted_engines") or []),
            candidate_packs=dict(cal_res.get("candidate_packs") or {}),
            report_md=report_md,
            report_md_path=md_path,
            dry_run=dry_run,
        )
        result_payload["pr_delivery"] = pr_delivery
        # Re-render markdown with PR URL included
        report_md = render_optimization_markdown_report(result_payload)
        md_path.write_text(report_md, encoding="utf-8")
    elif all_gates_ok and apply_local and not dry_run:
        pstore = get_param_store(params_dir=params_dir or get_params_write_dir())
        written = []
        for eid in cal_res.get("promoted_engines") or []:
            pack = ParamPack.from_dict(cal_res["candidate_packs"][eid])
            written.append(str(pstore.save_and_activate_pack(pack, activate=True)))
        pr_delivery = {"pr_created": False, "applied_locally": True, "written_packs": written}
        result_payload["pr_delivery"] = pr_delivery
    else:
        logger.info("[6/6] Decision=%s -> skipping PR creation (diagnostic report persisted to %s)", decision, md_path)

    json_path.write_text(json.dumps(result_payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    result_payload["report_md_path"] = str(md_path)
    result_payload["report_json_path"] = str(json_path)
    return result_payload


def _resolve_opponent_name_from_id(
    opp_id: Optional[int],
    team_db_path: Optional[Path] = None,
    lake_db_path: Optional[Path] = None,
) -> Optional[str]:
    if not opp_id or int(opp_id) <= 0:
        return None
    oid = int(opp_id)
    for cand_p in (lake_db_path or get_master_lake_db_path(), team_db_path):
        if cand_p is None or not Path(cand_p).exists():
            continue
        try:
            with DuckDBClient(Path(cand_p)) as db:
                st = StorageFacade(db.conn)
                tm = st.lake.get_all_teams_master().get(oid)
                if tm and tm.get("team_name"):
                    return str(tm["team_name"])
                om = st.baselines.get_opponent_map().get(oid)
                if om and om.get("team_name"):
                    return str(om["team_name"])
        except Exception:
            continue
    return None


def _parse_execution_mode(raw: Any) -> ExecutionMode:
    s = str(raw or "LIVE_STRICT").strip().upper()
    aliases = {
        "LIVE": ExecutionMode.LIVE_STRICT,
        "LIVE_STRICT": ExecutionMode.LIVE_STRICT,
        "OFFLINE": ExecutionMode.OFFLINE_DETERMINISTIC,
        "OFFLINE_DETERMINISTIC": ExecutionMode.OFFLINE_DETERMINISTIC,
        "REPLAY": ExecutionMode.CAUSAL_REPLAY,
        "CAUSAL_REPLAY": ExecutionMode.CAUSAL_REPLAY,
    }
    if s in aliases:
        return aliases[s]
    return ExecutionMode(s)


def run_declarative_intent(
    spec_dict: Dict[str, Any],
    cfg: Optional[Dict[str, Any]] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    V5.0 Flexible Downstream Agent Intent Dispatcher:
      Routes arbitrary declarative JSON directives (both flat legacy intents and nested
      `AnalysisIntent` schemas containing `acquisition` / `iteration` / `report`) across
      three zero-lock-in capabilities:
        - `intent="acquire"`: executes `AcquisitionSpec` (any league IDs/slugs, teams, matches, availability)
        - `intent="iterate"`: executes optional `AcquisitionSpec` + `ModelIterationSpec` (Engine 4 optimization)
        - `intent="report"`: resolves `ReportSpec` prerequisites via `DataGapResolver` then renders report(s)
    """
    raw_spec = dict(spec_dict or {})
    # Support nested AnalysisIntent composite payload (`{"intent_id":..., "execution_mode":"live", "report":{...}}`)
    nested_acq = raw_spec.get("acquisition") if isinstance(raw_spec.get("acquisition"), dict) else None
    nested_iter = raw_spec.get("iteration") if isinstance(raw_spec.get("iteration"), dict) else None
    nested_rep = raw_spec.get("report") if isinstance(raw_spec.get("report"), dict) else None

    if nested_rep is not None and not raw_spec.get("intent") and nested_iter is None:
        # Optionally run nested acquisition first, then dispatch one or more report_types
        acq_res = None
        if nested_acq is not None:
            acq_out = run_declarative_intent({"intent": "acquire", **nested_acq}, cfg=cfg, out_dir=out_dir)
            acq_res = acq_out.get("result")
        rep_types_raw = nested_rep.get("report_types")
        if isinstance(rep_types_raw, (list, tuple)) and rep_types_raw:
            rep_types = [str(x).strip().lower() for x in rep_types_raw if str(x).strip()]
        else:
            rep_types = [str(nested_rep.get("report_type") or "preview").strip().lower()]
        exec_mode_val = nested_rep.get("execution_mode") or raw_spec.get("execution_mode") or "LIVE_STRICT"
        results_by_type: Dict[str, Any] = {}
        for rt in rep_types:
            flat_rep = {
                **{k: v for k, v in raw_spec.items() if k not in ("acquisition", "iteration", "report")},
                **{k: v for k, v in nested_rep.items() if k != "report_types"},
                "intent": "report",
                "report_type": rt,
                "execution_mode": exec_mode_val,
            }
            results_by_type[rt] = run_declarative_intent(flat_rep, cfg=cfg, out_dir=out_dir)
        if len(rep_types) == 1 and acq_res is None:
            out_single = dict(results_by_type[rep_types[0]])
            if raw_spec.get("intent_id"):
                out_single["intent_id"] = str(raw_spec["intent_id"])
            return out_single
        all_ok = all(r.get("status") == "OK" for r in results_by_type.values())
        return {
            "intent": "report",
            "intent_id": str(raw_spec.get("intent_id") or "nested_report"),
            "status": "OK" if all_ok else "PARTIAL_OR_BLOCKED",
            "acquisition_result": acq_res,
            "reports": results_by_type,
        }

    if nested_iter is not None and not raw_spec.get("intent"):
        flat_iter = {
            **{k: v for k, v in raw_spec.items() if k not in ("iteration", "report")},
            **nested_iter,
            "intent": "iterate",
            "execution_mode": nested_iter.get("execution_mode") or raw_spec.get("execution_mode") or "LIVE_STRICT",
        }
        return run_declarative_intent(flat_iter, cfg=cfg, out_dir=out_dir)

    if nested_acq is not None and not raw_spec.get("intent") and nested_iter is None and nested_rep is None:
        flat_acq = {
            **{k: v for k, v in raw_spec.items() if k != "acquisition"},
            **nested_acq,
            "intent": "acquire",
        }
        return run_declarative_intent(flat_acq, cfg=cfg, out_dir=out_dir)

    intent = str(raw_spec.get("intent") or "").strip().lower()
    if not intent:
        if "report_type" in raw_spec or "report_types" in raw_spec:
            intent = "report"
        elif "target_engines" in raw_spec or "iteration_mode" in raw_spec:
            intent = "iterate"
        else:
            intent = "acquire"

    # Resolve club config cleanly for arbitrary clubs without ever mutating an unrelated club's config/DB!
    req_team_key = str(raw_spec.get("team_key") or "").strip() or None
    req_team_id = int(raw_spec["team_id"]) if raw_spec.get("team_id") is not None else None
    if req_team_key is not None or req_team_id is not None:
        base_cfg = resolve_or_build_team_config(
            team_key=req_team_key,
            team_id=req_team_id,
            team_name=str(raw_spec.get("team_name") or "").strip() or None,
            league_slug=str(raw_spec.get("league") or "").strip() or None,
        )
    elif isinstance(cfg, dict) and cfg:
        base_cfg = dict(cfg)
    else:
        base_cfg = resolve_or_build_team_config(team_key="ac_milan")

    if intent == "acquire":
        spec = AcquisitionSpec(
            spec_id=str(raw_spec.get("spec_id") or raw_spec.get("intent_id") or "acq_intent"),
            league_ids=tuple(int(x) for x in (raw_spec.get("league_ids") or [])),
            league_slugs=tuple(str(x) for x in (raw_spec.get("league_slugs") or [])),
            team_ids=tuple(int(x) for x in (raw_spec.get("team_ids") or [])),
            team_slugs=tuple(str(x) for x in (raw_spec.get("team_slugs") or [])),
            match_ids=tuple(int(x) for x in (raw_spec.get("match_ids") or [])),
            seasons=tuple(str(x) for x in (raw_spec.get("seasons") or [])),
            teams_limit=int(raw_spec.get("teams_limit", 20)),
            matches_per_team=int(raw_spec["matches_per_team"]) if raw_spec.get("matches_per_team") is not None else None,
            competition_only=bool(raw_spec.get("competition_only", True)),
            season_only=bool(raw_spec.get("season_only", True)),
            include_primary_all_comps=bool(raw_spec.get("include_primary_all_comps", True)),
            include_availability=bool(raw_spec.get("include_availability", True)),
            include_tm_injuries=bool(raw_spec.get("include_tm_injuries", True)),
            include_opponent_league_tables=bool(raw_spec.get("include_opponent_league_tables", True)),
            allow_network=bool(raw_spec.get("allow_network", True)),
            max_new_fetches=int(raw_spec.get("max_new_fetches", 250)),
            instruction_summary=str(raw_spec.get("instruction_summary") or ""),
        )
        res = execute_acquisition_spec(spec, cfg=base_cfg)
        return {"intent": "acquire", "spec": spec.to_dict(), "result": res}

    if intent == "iterate":
        acq_raw = raw_spec.get("acquisition")
        acq_res = None
        league_ref = raw_spec.get("league")
        if isinstance(acq_raw, dict):
            acq_out = run_declarative_intent({"intent": "acquire", **acq_raw}, cfg=base_cfg, out_dir=out_dir)
            acq_res = acq_out.get("result")
            if not league_ref:
                if acq_raw.get("league_slugs"):
                    league_ref = str(acq_raw["league_slugs"][0])
                elif acq_raw.get("league_ids"):
                    league_ref = str(acq_raw["league_ids"][0])

        exec_mode = _parse_execution_mode(raw_spec.get("execution_mode"))
        mspec = ModelIterationSpec(
            spec_id=str(raw_spec.get("spec_id") or raw_spec.get("intent_id") or "iter_intent"),
            target_engines=tuple(str(x) for x in (raw_spec.get("target_engines") or ["all"])),
            iteration_mode=str(raw_spec.get("iteration_mode") or "full_evolution"),
            feature_tiers=tuple(int(x) for x in (raw_spec.get("feature_tiers") or (1, 2, 3))),
            enable_nested_cv=bool(raw_spec.get("enable_nested_cv", True)),
            enable_market_benchmark=bool(raw_spec.get("enable_market_benchmark", True)),
            param_scope=raw_spec.get("param_scope"),
            n_trials=int(raw_spec.get("n_trials", 40)),
            n_outer_folds=int(raw_spec.get("n_outer_folds", 5)),
            embargo_days=int(raw_spec.get("embargo_days", 3)),
            random_seed=int(raw_spec.get("random_seed", 42)),
            execution_mode=exec_mode,
            create_pr=bool(raw_spec.get("create_pr", False)),
            instruction_summary=str(raw_spec.get("instruction_summary") or ""),
        )
        opt_res = run_autonomous_optimization_workflow(
            cfg=base_cfg,
            league=league_ref,
            teams_limit=int(raw_spec.get("teams_limit", 20)),
            matches_per_team=int(raw_spec["matches_per_team"]) if raw_spec.get("matches_per_team") is not None else None,
            competition_only=bool(raw_spec.get("competition_only", True)),
            season_only=bool(raw_spec.get("season_only", True)),
            target_engines=list(mspec.target_engines),
            param_scope=mspec.param_scope,
            n_trials=mspec.n_trials,
            n_outer_folds=mspec.n_outer_folds,
            embargo_days=mspec.embargo_days,
            random_seed=mspec.random_seed,
            allow_network=(exec_mode == ExecutionMode.LIVE_STRICT and bool(raw_spec.get("allow_network", True))),
            create_pr=mspec.create_pr,
            dry_run=bool(raw_spec.get("dry_run", False)),
            apply_local=bool(raw_spec.get("apply_local", False)),
            instruction=mspec.instruction_summary,
            out_dir=out_dir,
            execution_mode=exec_mode,
            feature_tiers=mspec.feature_tiers,
            enable_nested_cv=mspec.enable_nested_cv,
            enable_market_benchmark=mspec.enable_market_benchmark,
            iteration_mode=mspec.iteration_mode,
        )
        return {"intent": "iterate", "spec": mspec.to_dict(), "acquisition_result": acq_res, "result": opt_res}

    if intent == "report":
        exec_mode = _parse_execution_mode(raw_spec.get("execution_mode"))
        eff_cfg = dict(base_cfg)
        rspec = ReportSpec(
            report_type=str(raw_spec.get("report_type") or "preview").lower(),
            team_key=str(eff_cfg["team_key"]),
            team_id=int(eff_cfg.get("fotmob_team_id") or 0),
            opponent_id=int(raw_spec["opponent_id"]) if raw_spec.get("opponent_id") is not None else None,
            opponent_name=raw_spec.get("opponent_name"),
            is_home=raw_spec.get("is_home"),
            match_id=int(raw_spec["match_id"]) if raw_spec.get("match_id") is not None else None,
            formation_override=raw_spec.get("formation_override"),
            rest_players=tuple(str(x) for x in (raw_spec.get("rest_players") or ())),
            execution_mode=exec_mode,
            auto_resolve_gaps=bool(raw_spec.get("auto_resolve_gaps", True)),
            fmt=str(raw_spec.get("fmt") or "all"),
            render_charts=bool(raw_spec.get("render_charts", True)),
        )

        tdb_p = get_team_db_path(eff_cfg["team_key"], for_write=False)
        eff_opp_name = rspec.opponent_name or _resolve_opponent_name_from_id(rspec.opponent_id, team_db_path=tdb_p)

        gap_report = None
        if rspec.auto_resolve_gaps:
            reqs: List[DataRequirement] = [
                DataRequirement(
                    requirement_id="report_primary_all_comps",
                    entity_type="team_all_comps",
                    entity_id=int(eff_cfg["fotmob_team_id"]),
                    entity_name=str(eff_cfg.get("team_name") or rspec.team_key),
                    min_matches=5,
                    include_all_comps=True,
                    include_availability=True,
                    mandatory=True,
                )
            ]
            opp_id = rspec.opponent_id
            opp_name = eff_opp_name or ""
            if opp_id is None and rspec.report_type in ("preview", "full"):
                if tdb_p.exists():
                    with DuckDBClient(tdb_p) as tdb:
                        up_df = StorageFacade(tdb.conn).matches.get_upcoming_fixture(int(eff_cfg["fotmob_team_id"]))
                        if up_df is not None and not up_df.empty:
                            r0 = up_df.iloc[0]
                            oid = int(r0.get("next_opponent_id") or 0) if r0.get("next_opponent_id") is not None else 0
                            if oid > 0:
                                opp_id = oid
                                opp_name = opp_name or str(r0.get("next_opponent_name") or "")
            if opp_id is not None and opp_id > 0:
                reqs.append(
                    DataRequirement(
                        requirement_id="report_opponent_complete",
                        entity_type="opponent",
                        entity_id=opp_id,
                        entity_name=opp_name or f"opp_{opp_id}",
                        min_matches=5,
                        include_availability=True,
                        include_league_table=True,
                        mandatory=(rspec.report_type == "preview"),
                    )
                )
            gap_report = resolve_and_fulfill_requirements(
                requirements=reqs,
                mode=exec_mode,
                cfg=eff_cfg,
                allow_network=(exec_mode == ExecutionMode.LIVE_STRICT),
            )
            if exec_mode == ExecutionMode.LIVE_STRICT and not gap_report.satisfied:
                return {
                    "intent": "report",
                    "status": "BLOCKED_DATA_GAPS",
                    "spec": rspec.to_dict(),
                    "data_gap_report": gap_report.to_dict(),
                }
            if not eff_opp_name and rspec.opponent_id:
                eff_opp_name = _resolve_opponent_name_from_id(rspec.opponent_id, team_db_path=tdb_p)

        if rspec.report_type == "availability":
            tdb_p = get_team_db_path(eff_cfg["team_key"], for_write=False)
            with DuckDBClient(tdb_p) as tdb:
                av = StorageFacade(tdb.conn).players.get_effective_availability(
                    int(eff_cfg["fotmob_team_id"]),
                    include_live_squad=True,
                    tm_club_id=eff_cfg.get("transfermarkt_club_id"),
                )
            return {
                "intent": "report",
                "status": "OK",
                "spec": rspec.to_dict(),
                "data_gap_report": gap_report.to_dict() if gap_report else None,
                "availability": {str(k): v for k, v in av.items()},
            }
        if rspec.report_type == "full":
            rep_out = run_full_analysis(
                eff_cfg,
                out_dir=out_dir,
                review_match_id=rspec.match_id,
                preview_opponent=eff_opp_name,
                preview_is_home=rspec.is_home,
                fmt=rspec.fmt,
                render_charts=rspec.render_charts,
                auto_fetch_opponent=(exec_mode == ExecutionMode.LIVE_STRICT),
            )
        else:
            mode_arg = "review" if rspec.report_type == "review" else "preview"
            rep_out = run_match_briefing(
                eff_cfg,
                mode=mode_arg,
                match_id=rspec.match_id,
                opponent=eff_opp_name,
                is_home=rspec.is_home,
                out_dir=out_dir,
                fmt=rspec.fmt,
                render_charts=rspec.render_charts,
                auto_fetch_opponent=(exec_mode == ExecutionMode.LIVE_STRICT),
                formation_override=rspec.formation_override,
                rest_players_override=list(rspec.rest_players) if rspec.rest_players else None,
            )
        return {
            "intent": "report",
            "status": "OK",
            "spec": rspec.to_dict(),
            "data_gap_report": gap_report.to_dict() if gap_report else None,
            "available": bool(rep_out.get("available", True)),
            "output_paths": rep_out.get("output_paths") or rep_out.get("files") or {},
        }

    raise ValueError(f"Unsupported declarative intent: {intent}")
