"""Human-readable vocabulary for reports.

Single source of truth for every label a coach, a sporting director or a fan
reads: metric names, plain-language meanings, direction (higher/lower is
better), enum wording and number formatting.

The meanings mirror the frozen formulas in ``src/engine1_talent.py`` and
``src/engine2_fatigue.py``. If a formula changes there, change the wording here
in the same commit; ``tests/test_report_readability.py`` fails when a metric the
framework emits has no entry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class MetricInfo:
    key: str
    label: str
    meaning: str
    better: str  # "high" | "low" | "neutral"
    kind: str  # "per90" | "pct" | "share" | "rating" | "sum" | "index" | "per_match"
    digits: int = 2
    # Set when the match-day (Actual) value is not computed the same way as the
    # long-term value, so a reader must not subtract one from the other.
    actual_caveat: str = ""


def _m(key: str, label: str, meaning: str, better: str, kind: str, digits: int = 2, actual_caveat: str = "") -> MetricInfo:
    return MetricInfo(key, label, meaning, better, kind, digits, actual_caveat)


PLAYER_METRICS: Dict[str, MetricInfo] = {
    m.key: m
    for m in [
        _m(
            "rating_avg_15m",
            "平均评分",
            "最近15场（单场出场至少45分钟）的 FotMob 评分平均值，满分10分。",
            "high",
            "rating",
        ),
        _m(
            "gs_weighted_xg_p90",
            "预期进球 xG",
            "按每次射门的机会质量估算“该进几个球”，折算成每90分钟；比分胶着的比赛权重更高。",
            "high",
            "per90",
        ),
        _m(
            "gs_weighted_xa_p90",
            "预期助攻 xA",
            "按传球造出的射门机会质量估算“该有几次助攻”，折算成每90分钟。",
            "high",
            "per90",
        ),
        _m(
            "chances_created_p90",
            "创造机会",
            "每90分钟送出多少次直接形成射门的传球。",
            "high",
            "per90",
        ),
        _m(
            "progression_passes_p90",
            "推进传球",
            "每90分钟把球向前送的次数：传入进攻三区的传球加上穿透防线的传球。",
            "high",
            "per90",
            actual_caveat="长期值的算法里除了“传入进攻三区的传球”，还加上数据商提供的“穿透防线的传球”（没有提供时按0计）；本场数值只统计前者。两者口径可能不同，不宜直接相减。",
        ),
        _m(
            "pass_acc_pct",
            "传球成功率",
            "传球成功次数占传球总次数的比例。",
            "high",
            "pct",
            digits=1,
        ),
        _m(
            "dribbles_succ_p90",
            "成功过人",
            "每90分钟带球过掉对手的次数。",
            "high",
            "per90",
        ),
        _m(
            "possession_lost_p90",
            "丢失球权",
            "每90分钟把球权丢给对手的次数（被抢断加上自己丢球）。",
            "low",
            "per90",
            actual_caveat="长期值的算法里除了“被抢断”，还加上数据商提供的“自己丢球”（没有提供时按0计）；本场数值只统计前者。两者口径可能不同，不宜直接相减。",
        ),
        _m(
            "dribbled_past_p90",
            "被过",
            "防守时每90分钟被对手带球过掉的次数。",
            "low",
            "per90",
        ),
        _m(
            "def_actions_p90",
            "防守动作",
            "每90分钟的抢断成功、拦截、封堵次数之和。",
            "high",
            "per90",
        ),
        _m(
            "aerials_won_p90",
            "争顶成功",
            "每90分钟赢下的空中对抗次数。",
            "high",
            "per90",
        ),
        _m(
            "fouls_drawn_p90",
            "造犯规",
            "每90分钟被对手犯规的次数。",
            "high",
            "per90",
        ),
        _m(
            "finishing_xgot_minus_xg",
            "射术",
            "射正球的质量（xGOT）减去机会本身的质量（xG）的累计值：正数表示射得比机会好，负数表示浪费了机会。",
            "high",
            "sum",
            actual_caveat="长期值是近期多场的累计，本场数值是单场，量级不同，不宜直接比；“赛后更新”是把本场数值加到累计值上（没有剔除滑出统计窗口的旧比赛）。",
        ),
        _m(
            "on_off_npxg_diff_p90",
            "在场影响 On-Off",
            "他在场时球队每90分钟的机会净差，减去他不在场时的机会净差；正数表示他在场球队踢得更好。只算11人对11人、不含点球的射门；按球队全部有效比赛计算，不限于近期样本；他整场没上的比赛全部算作“不在场”；在场、不在场都需满180分钟才计算。",
            "high",
            "per90",
        ),
        _m(
            "gk_goals_prevented",
            "扑救贡献",
            "门将按射正质量“本该丢的球”减去实际丢球的累计值：正数表示少丢了球。",
            "high",
            "sum",
            actual_caveat="长期值是近期多场的累计，本场数值是单场，量级不同，不宜直接比；“赛后更新”是把本场数值加到累计值上（没有剔除滑出统计窗口的旧比赛）。",
        ),
        _m(
            "consistency_cv",
            "评分波动率",
            "评分的标准差除以平均分；数值越小发挥越稳定，达到0.12视为起伏偏大。",
            "low",
            "index",
            digits=3,
        ),
        _m(
            "cards_p90",
            "纪律分",
            "每90分钟的吃牌量：黄牌记1，红牌记2。",
            "low",
            "per90",
        ),
    ]
}

TEAM_METRICS: Dict[str, MetricInfo] = {
    m.key: m
    for m in [
        _m(
            "bayesian_smoothed_npxg_pm",
            "场均创造的机会（NPxG）",
            "每场比赛创造的非点球预期进球，可以理解为“按机会质量每场该进几个球”。这是平滑后的数值，不是简单平均：实际均值和程序设定的基准 1.32 按“比赛场数比5”加权（15场时基准占25%），所以强队会被拉低一点，弱队会被拉高一点。",
            "high",
            "per_match",
        ),
        _m(
            "bayesian_smoothed_npxga_pm",
            "场均放给对手的机会（NPxGA）",
            "每场比赛让对手获得的非点球预期进球，可以理解为“按机会质量每场该丢几个球”。和“场均创造的机会”一样是向基准 1.32 平滑后的数值，不是简单平均。",
            "low",
            "per_match",
        ),
        _m(
            "opp_adjusted_attack_excess_pm",
            "进攻超额（按对手强弱修正）",
            "每场创造的非点球机会，减去这些对手在联赛积分榜上的场均被打出的预期进球（含点球，也含和本队的比赛，经过平滑）；正数表示比别人更能打穿同样的对手。联赛榜上找不到的对手（如杯赛对手）按基准 1.32 计。",
            "high",
            "per_match",
        ),
        _m(
            "opp_adjusted_defense_excess_pm",
            "防守超额（按对手强弱修正）",
            "这些对手在联赛积分榜上的场均预期进球（含点球，也含和本队的比赛，经过平滑），减去本队实际放给他们的非点球机会；正数表示把对手压得比平时更低。联赛榜上找不到的对手按基准 1.32 计。",
            "high",
            "per_match",
        ),
        _m(
            "finishing_xgot_minus_xg",
            "全队射术",
            "全队射正球的质量减去机会本身质量的累计值：正数表示把握机会好，负数表示浪费机会。",
            "high",
            "sum",
        ),
        _m(
            "gk_goals_prevented_total",
            "门将扑救贡献",
            "按对手射正质量“本该丢的球”减去实际丢球的累计值：正数表示门将帮球队少丢了球。",
            "high",
            "sum",
        ),
        _m(
            "avg_half_pitch_tilt",
            "控场（场地倾斜度）",
            "双方在各自进攻半场的传球中，本队所占的比例；高于50%表示更多时间把球压在对方半场。",
            "high",
            "share",
            digits=1,
        ),
        _m(
            "avg_proxy_ppda",
            "防守动作密度（近似逼抢）",
            "对手在自己半场每传多少脚球，本队才做出一次防守动作。它把全场任何位置的防守动作都算进去，所以被压着防守的球队数值也会偏低；不等同于通行的 PPDA，不能和外部数据比较。",
            "low",
            "index",
        ),
    ]
}

TEAM_CONTEXT_METRICS: Dict[str, MetricInfo] = {
    m.key: m
    for m in [
        _m(
            "open_play_xg_diff_total",
            "运动战机会净差",
            "运动战中创造的 xG 减去放给对手的 xG，近期多场累计；正数表示运动战占优。",
            "high",
            "sum",
        ),
        _m(
            "set_play_xg_diff_total",
            "定位球机会净差",
            "定位球中创造的 xG 减去放给对手的 xG，近期多场累计；正数表示定位球占优。",
            "high",
            "sum",
        ),
        _m(
            "gs_weighted_11v11_npxg_diff",
            "胶着局面的机会净差",
            "只算11人对11人、不含点球，并且比分越接近权重越高的机会净差累计值。",
            "high",
            "sum",
        ),
    ]
}

LINE_LABELS = {"GK": "门将", "DEF": "后卫", "MID": "中场", "FWD": "前锋"}
LINE_ORDER = ("GK", "DEF", "MID", "FWD")

STATE_LABELS = {
    "long": "长期水平",
    "expected": "本场预期",
    "actual": "本场实际",
    "updated_long": "赛后更新",
}
STATE_MEANINGS = {
    "long": "到本场开赛前为止的稳定水平（默认取最近约900分钟出场的数据）。这是判断一个球员“本来有多强”的基准。",
    "expected": "在长期水平上，按近14天体能负荷、伤病标签和本场对手强弱做小幅调整后的预期。未计入主场优势，也不是预测首发。",
    "actual": "本场比赛里实际打出来的数据。赛中报告里是临时数据，赛后可能被数据商修正。",
    "updated_long": "把本场实际按出场分钟并入长期水平后的新长期值。只在赛后出现，且只对本场有数据的指标计算。",
}

PHASE_LABELS = {"pre": "赛前", "live": "赛中", "post": "赛后"}

LOAD_LABELS = {
    "GREEN_OK": "绿灯",
    "AMBER_WATCH": "黄灯",
    "RED_HIGH_RISK": "红灯",
    "UNKNOWN": "无记录",
}
LOAD_MEANINGS = {
    "GREEN_OK": "近14天出场不到225分钟，负荷正常",
    "AMBER_WATCH": "近14天出场达到225分钟，需要关注",
    "RED_HIGH_RISK": "近14天出场达到315分钟，负荷偏高",
    "UNKNOWN": "近14天没有出场记录",
}
LOAD_TONES = {"GREEN_OK": "ok", "AMBER_WATCH": "warn", "RED_HIGH_RISK": "danger", "UNKNOWN": "muted"}

TIER_LABELS = {"core": "核心样本", "small_sample": "小样本"}
TIER_MEANINGS = {
    "core": "近期出场至少270分钟，数据可以当作近期水平来读",
    "small_sample": "近期出场不足270分钟，数据只能当线索，不能当结论",
}

INSIGHT_KIND_LABELS = {
    "fatigue_drag": "体能负荷",
    "injury_drag": "伤病",
    "system_value": "体系价值",
    "volatility": "发挥稳定性",
    "small_sample": "样本不足",
    "finishing_variance": "射门转化",
    "gk_variance": "门将扑救",
    "delivery_gap": "本场兑现",
    "long_update": "长期评分更新",
    "team_attack": "球队进攻",
    "team_defense": "球队防守",
    "team_finishing": "球队射术",
    "matchup_edge": "对位优势",
    "matchup_risk": "对位风险",
}
# Which reader each kind of finding matters most to (drives the audience chips).
INSIGHT_KIND_AUDIENCES = {
    "fatigue_drag": ("coach", "director"),
    "injury_drag": ("fan", "coach", "director"),
    "system_value": ("coach", "director"),
    "volatility": ("coach", "director"),
    "small_sample": ("director",),
    "finishing_variance": ("fan", "coach"),
    "gk_variance": ("fan", "coach"),
    "delivery_gap": ("fan", "coach"),
    "long_update": ("director",),
    "team_attack": ("fan", "coach", "director"),
    "team_defense": ("fan", "coach", "director"),
    "team_finishing": ("fan", "coach"),
    "matchup_edge": ("fan", "coach"),
    "matchup_risk": ("fan", "coach"),
}
INSIGHT_KIND_ORDER = (
    "delivery_gap",
    "long_update",
    "matchup_edge",
    "matchup_risk",
    "team_attack",
    "team_defense",
    "team_finishing",
    "injury_drag",
    "fatigue_drag",
    "system_value",
    "finishing_variance",
    "gk_variance",
    "volatility",
    "small_sample",
)

# Wording for the machine evidence attached to insights and cross-checks.
EVIDENCE_LABELS = {
    "mins_14d": "近14天出场分钟",
    "load_light_14d": "负荷灯",
    "load_light": "负荷灯",
    "rating_long": "长期评分",
    "rating_expected": "本场预期评分",
    "rating_actual": "本场实际评分",
    "current_tm_injury": "伤病标签",
    "is_muscle_injury": "是否肌肉伤",
    "confidence": "数据可信度",
    "on_off_npxg_diff_p90": "在场影响 On-Off",
    "gs_weighted_xg_p90": "预期进球 xG（每90分钟）",
    "consistency_cv": "评分波动率",
    "window_mins": "样本分钟",
    "sample_tier": "样本类型",
    "threshold": "门槛（分钟）",
    "finishing_xgot_minus_xg": "射术（累计）",
    "finishing": "全队射术（累计）",
    "gk_goals_prevented": "扑救贡献（累计）",
    "delta": "差值",
    "long": "长期评分",
    "updated_long": "赛后更新评分",
    "npxg_pm": "场均创造的机会",
    "npxga_pm": "场均放给对手的机会",
    "home_npxga_pm": "主队场均放给对手的机会",
    "away_npxg_pm": "客队场均创造的机会",
    "home_npxg_pm": "主队场均创造的机会",
    "away_npxga_pm": "客队场均放给对手的机会",
    "own_npxg": "本队场均创造的机会",
    "opp_npxga": "对手场均放出的机会",
    "own_npxga": "本队场均放给对手的机会",
    "opp_npxg": "对手场均创造的机会",
    "opp_npxg_pm": "对手场均创造的机会",
    "opp_proxy_ppda": "对手的防守动作密度",
    "opp_gk": "对方门将",
    "opp_gk_goals_prevented": "对方门将扑救贡献（累计）",
    "opp_team": "对手",
    "team": "球队",
    "line": "位置",
    "fwd_dribbles_succ_p90_avg": "前锋平均成功过人（每90分钟）",
    "def_actions_p90_avg": "后卫平均防守动作（每90分钟）",
}
# Evidence fields that are bookkeeping, not something a reader needs to see.
EVIDENCE_HIDDEN = {"source", "source_path", "source_long", "phase", "provisional"}

CROSSCHECK_STATUS_LABELS = {
    "consistent": "两队数据互相印证",
    "weak": "证据偏弱，需人工复核",
    "conflict": "两队数据互相矛盾，需人工复核",
}
CROSSCHECK_STATUS_TONES = {"consistent": "ok", "weak": "warn", "conflict": "danger"}

VETO_STATUS_LABELS = {"unchecked": "未核查", "cleared": "已核查通过", "vetoed": "已否决"}
VETO_STATUS_TONES = {"unchecked": "warn", "cleared": "ok", "vetoed": "danger"}

CHANNEL_LABELS = {
    "Left_Wing": "左边路",
    "Left_HalfSpace": "左肋",
    "Center": "中路",
    "Right_HalfSpace": "右肋",
    "Right_Wing": "右边路",
}
CHANNEL_ORDER = ("Left_Wing", "Left_HalfSpace", "Center", "Right_HalfSpace", "Right_Wing")

UNAVAILABLE_TYPE_LABELS = {
    "injury": "伤病",
    "suspension": "停赛",
    "internationalDuty": "国家队征召",
}
CARD_LABELS = {"Yellow": "黄牌", "Red": "红牌", "YellowRed": "两黄变一红"}
GOAL_DESCRIPTION_LABELS = {
    "Overhead kick": "倒钩射门",
    "Header": "头球",
    "Penalty": "点球",
    "Free kick": "任意球",
    "Own goal": "乌龙球",
    "Left foot": "左脚射门",
    "Right foot": "右脚射门",
    "Volley": "凌空射门",
}
SHOT_SITUATION_LABELS = {
    "RegularPlay": "运动战",
    "FromCorner": "角球",
    "SetPiece": "定位球",
    "FreeKick": "任意球",
    "Penalty": "点球",
    "FastBreak": "快速反击",
    "ThrowInSetPiece": "界外球配合",
    "IndividualPlay": "个人突破",
}
SHOT_OUTCOME_LABELS = {
    "AttemptSaved": "被扑出或被挡出",
    "Miss": "射偏",
    "Goal": "进球",
    "Post": "中柱",
}

# Half-time team numbers from the live analyzer, grouped the way a bench reads them.
LIVE_FUNNEL_GROUPS: List[Tuple[str, List[Tuple[str, str]]]] = [
    (
        "机会与射门",
        [
            ("xg", "预期进球 xG"),
            ("npxg", "非点球预期进球 NPxG"),
            ("open_play_xg", "运动战 xG"),
            ("set_play_xg", "定位球 xG"),
            ("shotmap_xg_exact_sum", "逐脚射门 xG 合计"),
            ("xgot_shotmap_sum", "射正质量 xGOT 合计"),
            ("shots_total", "射门"),
            ("shots_on_target", "射正"),
            ("shots_off_target", "射偏"),
            ("shots_blocked", "被封堵的射门"),
            ("shots_inside_box", "禁区内射门"),
            ("shots_outside_box", "禁区外射门"),
            ("big_chances", "绝佳机会"),
            ("big_chances_missed", "错失绝佳机会"),
            ("saved_off_line_for", "被门线解围"),
            ("xg_per_shot", "每脚射门的 xG"),
            ("xg_per_box_touch", "每次禁区触球的 xG"),
            ("touches_opp_box", "对方禁区内触球"),
            ("corners", "角球"),
            ("offsides", "越位"),
        ],
    ),
    (
        "控球与传球",
        [
            ("possession_pct", "控球率（%）"),
            ("passes_total", "传球"),
            ("passes_accurate", "成功传球"),
            ("pass_acc_pct", "传球成功率（%）"),
            ("own_half_passes", "本方半场传球"),
            ("opp_half_passes", "对方半场传球"),
            ("long_balls_acc", "成功长传"),
            ("long_balls_att_est", "长传尝试（估算）"),
            ("long_balls_pct", "长传成功率（%）"),
            ("crosses_acc", "成功传中"),
            ("crosses_att_est", "传中尝试（估算）"),
            ("crosses_pct", "传中成功率（%）"),
            ("dribbles_succ", "成功过人"),
            ("dribbles_pct", "过人成功率（%）"),
        ],
    ),
    (
        "防守与对抗",
        [
            ("def_actions", "防守动作（抢断＋拦截＋犯规）"),
            ("tackles", "抢断"),
            ("interceptions", "拦截"),
            ("blocks", "封堵"),
            ("clearances", "解围"),
            ("keeper_saves", "门将扑救"),
            ("duels_won", "赢得对抗"),
            ("ground_duels_won", "赢得地面对抗"),
            ("ground_duels_pct", "地面对抗成功率（%）"),
            ("aerials_won", "赢得争顶"),
            ("aerials_pct", "争顶成功率（%）"),
            ("fouls", "犯规"),
            ("yellow_cards", "黄牌"),
            ("red_cards", "红牌"),
        ],
    ),
    (
        "对照赛前水平",
        [
            ("pre_match_expected_1h_xg", "赛前预期的上半场 xG"),
            ("xg_vs_pre_match_1h_delta", "上半场 xG 减去赛前预期"),
            ("half_pitch_tilt_1h", "上半场控场（场地倾斜度）"),
            ("pre_match_avg_half_pitch_tilt", "长期平均控场"),
            ("half_pitch_tilt_delta", "控场减去长期平均"),
            ("proxy_ppda_1h", "上半场防守动作密度（越低越密）"),
            ("pre_match_avg_proxy_ppda", "长期平均防守动作密度"),
            ("proxy_ppda_delta", "防守动作密度减去长期平均"),
            ("opp_proxy_ppda_1h", "对手上半场防守动作密度"),
            ("low_possession_exhaustion_flag", "低控球消耗预警"),
        ],
    ),
]

# Full-time team stats as published by the data provider.
TEAM_STAT_GROUP_LABELS = {
    "top_stats": "关键数据",
    "shots": "射门",
    "expected_goals": "预期进球",
    "passes": "传球",
    "defense": "防守",
    "duels": "对抗",
    "discipline": "纪律",
}
TEAM_STAT_LABELS = {
    "BallPossesion": "控球率（%）",
    "expected_goals": "预期进球 xG",
    "total_shots": "射门",
    "ShotsOnTarget": "射正",
    "ShotsOffTarget": "射偏",
    "blocked_shots": "被封堵的射门",
    "shots_woodwork": "击中门框",
    "shots_inside_box": "禁区内射门",
    "shots_outside_box": "禁区外射门",
    "touches_opp_box": "对方禁区内触球",
    "big_chance": "绝佳机会",
    "big_chance_missed_title": "错失绝佳机会",
    "accurate_passes": "成功传球（成功率）",
    "yellow_cards": "黄牌",
    "red_cards": "红牌",
    "corners": "角球",
    "expected_goals_open_play": "运动战 xG",
    "expected_goals_set_play": "定位球 xG",
    "expected_goals_non_penalty": "非点球 xG",
    "expected_goals_on_target": "射正质量 xGOT",
    "passes": "传球",
    "own_half_passes": "本方半场传球",
    "opposition_half_passes": "对方半场传球",
    "long_balls_accurate": "成功长传（成功率）",
    "accurate_crosses": "成功传中（成功率）",
    "player_throws": "界外球",
    "Offsides": "越位",
    "matchstats.headers.tackles": "抢断",
    "interceptions": "拦截",
    "shot_blocks": "封堵射门",
    "clearances": "解围",
    "keeper_saves": "门将扑救",
    "duel_won": "赢得对抗",
    "ground_duels_won": "赢得地面对抗（成功率）",
    "aerials_won": "赢得争顶（成功率）",
    "dribbles_succeeded": "成功过人（成功率）",
    "fouls": "犯规",
}

SUB_REASON_LABELS = {"tactical": "战术调整", "injury": "伤病"}
WEATHER_LABELS = {
    "Clear": "晴",
    "Sunny": "晴",
    "Partly cloudy": "少云",
    "Mostly cloudy": "多云",
    "Cloudy": "多云",
    "Overcast": "阴",
    "Rain": "雨",
    "Light rain": "小雨",
    "Heavy rain": "大雨",
    "Snow": "雪",
    "Fog": "雾",
}
# Half-time funnel fields published as a 0-1 share; shown to readers as a percentage.
LIVE_FUNNEL_SHARE_KEYS = {"half_pitch_tilt_1h", "pre_match_avg_half_pitch_tilt", "half_pitch_tilt_delta"}

# Second-half projections emitted by the live analyzer (appendix material only).
SECOND_HALF_MODEL_LABELS = {
    "model_b_bayesian_live_posterior": "主推演：用上半场表现修正后的下半场",
    "model_a_prior_conditional_0_0_ht": "对照推演：只按赛前判断，不看上半场表现",
    "scenario_1_lowblock_plus_counter": "情景一：客队继续低位防守打反击",
    "scenario_2_milan_breaks_lock_early": "情景二：主队下半场早早打破僵局",
}
SECOND_HALF_SCRIPT_LABELS = {
    "p_home_scores_in_61_75_kill_zone": "主队在第61到75分钟进球的概率",
    "p_home_wins_given_level_at_60": "第60分钟仍是平局时，主队最终获胜的概率",
    "p_draw_given_level_at_60": "第60分钟仍是平局时，最终打平的概率",
    "p_0_0_ft_given_0_0_at_60": "第60分钟仍是0比0时，最终0比0的概率",
    "p_next_goal_home_among_non_0_0_2h": "下半场有进球时，下一球由主队打进的概率",
}

LIVE_DRAIN_LABELS = [
    ("duel_event_density_1h", "上半场对抗与防守事件数"),
    ("duel_event_density_90m_pace", "按这个节奏踢满全场的对抗与防守事件数（上半场乘以2）"),
    ("pre_match_prev_density_home", "主队上一场比赛的对抗与防守事件数"),
    ("pre_match_prev_density_away", "客队上一场比赛的对抗与防守事件数"),
    ("home_low_possession_exhaustion", "主队低控球消耗预警"),
    ("away_low_possession_exhaustion", "客队低控球消耗预警"),
    ("away_clearances_1h", "客队上半场解围次数"),
    ("home_rest_hours_pre", "主队赛前休息小时"),
    ("away_rest_hours_pre", "客队赛前休息小时"),
    ("rest_diff_home_minus_away_hours", "主队比客队多休息的小时数"),
]

# Plain wording for validation outcomes shown in the report's status banner.
ISSUE_LABELS = {
    "manual_veto_pending": "人工核查清单还有项目没有核查",
    "manual_veto_blocked": "人工核查清单里有项目被否决",
    "manual_veto_incomplete": "人工核查清单不完整",
    "manual_veto_cleared_no_timestamp": "人工核查清单里有已核查的项目没有记录时间",
    "offline_bot_not_opted_in": "核查清单由脚本勾选，但没有声明这是离线验收",
    "crosscheck_weak": "两队数据交叉验证里有证据偏弱的判断",
    "crosscheck_conflict": "两队数据交叉验证里有互相矛盾的判断",
    "crosscheck_empty": "缺少两队数据交叉验证",
    "insights_too_few": "洞察数量不足",
    "insight_without_evidence": "有洞察缺少数据依据",
    "roster_too_thin": "球员数量不足",
    "team_radars_missing": "缺少球队雷达图",
    "player_radars_missing": "球员雷达图数量不足",
    "live_actual_coverage": "赛中有本场评分的球员太少",
    "live_not_provisional": "赛中数据没有标记为临时数据",
    "post_four_state_coverage": "赛后四种数据状态齐全的球员太少",
    "audience_views_missing": "缺少球迷、教练、体育总监三个视角的解读",
    "audience_view_thin": "某个读者视角的要点不足",
    "player_notes_missing": "有球员缺少三个视角的说明",
    "fake_zero_rating_actual": "有球员的本场评分被错误地记为0",
    "fake_zero_rating_long": "有球员的长期评分被错误地记为0",
    "non_finite_metric": "有指标不是有效数字",
    "updated_without_observation": "有指标没有本场数据却出现了赛后更新值",
}

MISSING_REASON_LABELS = {
    "noncredible_long_rating": "长期评分不可信，按没有数据处理",
    "absent_in_engine1_row": "没有长期数据",
    "not_observed_no_ft_row": "本场没有出场数据",
    "not_observed_for_metric": "本场没有这项数据",
}

# Match-day values the report pipeline reads. A metric outside these sets has no match value
# because it is not wired in yet, which is a different statement from "the provider gave none".
LIVE_ACTUAL_KEYS = frozenset({
    "rating_avg_15m",
    "gs_weighted_xg_p90",
    "gs_weighted_xa_p90",
    "chances_created_p90",
    "progression_passes_p90",
    "dribbles_succ_p90",
    "possession_lost_p90",
    "dribbled_past_p90",
    "def_actions_p90",
    "fouls_drawn_p90",
})
POST_ACTUAL_KEYS = LIVE_ACTUAL_KEYS | frozenset({"aerials_won_p90", "finishing_xgot_minus_xg", "gk_goals_prevented"})
# Metrics that only exist across several matches: one match cannot produce a value.
MULTI_MATCH_ONLY_KEYS = frozenset({"consistency_cv", "on_off_npxg_diff_p90"})

RATING_BANDS: Tuple[Tuple[float, str], ...] = (
    (7.5, "很高"),
    (7.0, "较高"),
    (6.5, "中等"),
    (0.0, "偏低"),
)
CONFIDENCE_BANDS: Tuple[Tuple[float, str], ...] = (
    (0.8, "高"),
    (0.6, "中"),
    (0.0, "低"),
)
RADAR_STRENGTH_MIN = 70.0
RADAR_WEAKNESS_MAX = 30.0

# Reading rules stated once so every number-to-word mapping in the report is auditable.
READING_RULES: List[Tuple[str, str]] = [
    (
        "评分档位",
        "平均评分达到7.5记为“很高”，7.0到7.5记为“较高”，6.5到7.0记为“中等”，低于6.5记为“偏低”。这是固定分数线，不是和联赛同位置球员比出来的排名；档位只是阅读辅助，数字本身才是依据。",
    ),
    (
        "强项与短板",
        "球员雷达图上某一项达到70分（满分100，按图上显示的整数分判断）记为强项，不高于30分记为短板。评分、负荷状态、稳定性三项不参与这个判断，门将的防守动作和少失误也不参与。都没有时，报告会直接说没有突出的强项或短板。",
    ),
    (
        "数据可信度",
        "0到1之间的综合分：出场分钟越多越高（不足270分钟0.35，满270分钟0.70，满600分钟0.82，满900分钟0.90）；评分波动率高于0.12扣0.08，近14天负荷黄灯扣0.04、红灯扣0.08，带伤病标签扣0.12；算本场预期时，伤病再乘0.92，负荷偏高再乘0.95；赛中数据再打八五折。达到0.8记为“高”，0.6到0.8记为“中”，低于0.6记为“低”。",
    ),
    (
        "负荷灯",
        "按近14天各项赛事的出场分钟：达到315分钟为红灯，达到225分钟为黄灯，其余为绿灯；“无记录”表示近14天没有出场。",
    ),
    (
        "球员的本场预期怎么算",
        "长期水平乘以三个系数：体能（红灯下调10%，黄灯下调5%）、伤病（肌肉伤下调12%，其他伤病标签下调7%）、对手强弱（最多上下8%）。体能和伤病系数作用于所有指标（包括传球成功率）；丢失球权、被过这类“越低越好”的指标反向上调，本身为负的数值会变得更负。对手强弱只修正一部分指标：前锋和中场的预期进球、预期助攻、创造机会、推进传球，按对手放给别人的机会多少修正；后卫和门将的防守动作、争顶、被过，按对手创造机会的多少修正。另外，对手的防守动作密度低于6.0时，前锋和中场的丢失球权上调6%、被过上调4%。评分只按体能和伤病系数的一半幅度调整，不做对手修正。未计入主场优势。",
    ),
    (
        "球队的本场预期怎么算",
        "本场预期创造的机会 = 本队场均创造的机会 × 对手场均放出的机会 ÷ 1.32；本场预期放给对手的机会同理。1.32 是程序里设定的固定基准，不是用本赛季联赛数据算出来的平均值。未计入主场优势，也不依赖预测首发。",
    ),
    (
        "谁更被看好",
        "比较两队“本场预期创造的机会”：相差达到0.3记为一方更被看好，否则记为势均力敌。",
    ),
    (
        "球队特点",
        "场均创造的机会达到1.45记为创造力强，不高于1.15记为偏弱；场均放给对手的机会达到1.55记为偏多，不高于1.15记为很少；全队射术累计达到+1.0记为把握机会好，不高于-1.0记为偏弱；控场达到55%记为压着对手踢，不高于45%记为被压着踢。其余都记为中等。",
    ),
    (
        "兑现偏差",
        "本场实际评分与本场预期评分相差达到0.35，才算“超出预期”或“低于预期”。半场评分只覆盖45分钟，和按全场比赛算出的预期不在同一把尺子上，赛中报告里这个差距只能当参考。",
    ),
    (
        "核心资产",
        "同时满足四条才列入：核心样本、平均评分不低于7.0、评分波动率低于0.12、没有伤病标签。",
    ),
    (
        "体系价值",
        "场上球员的在场影响（On-Off）不低于0.40，而个人预期进球低于每90分钟0.25：说明贡献可能主要体现在球队整体，而不是个人数据。门将不参与这项判断；后卫本来就很少射门，这条对后卫只能当线索。",
    ),
    (
        "赛后更新怎么算",
        "每90分钟类指标和评分：把长期值和本场值按分钟加权平均（长期值按近期样本分钟，本场值按本场出场分钟）。"
        "射术、扑救贡献这两项累计值：把本场数值加到长期累计上。"
        "平均评分只统计出场至少45分钟的比赛，所以本场出场不足45分钟的球员，长期评分保持不变。"
        "这些都是可以复算的近似，没有重新滑动统计窗口，也不是统计意义上的后验估计；本场没有数据的指标不更新。",
    ),
    (
        "洞察的入选门槛",
        "射门转化偏低：前锋的射术累计不高于-0.15。门将扑救贡献：累计值的绝对值达到0.8。发挥起伏：评分波动率达到0.12，且近期样本满270分钟。"
        "本场兑现：本场评分和赛前预期相差达到0.35。长期评分更新：变动达到0.05（榜单里列出变动达到0.01的全部球员）。"
        "对位优势：进攻方场均创造的机会加上防守方场均放出的机会，比2.64多出0.25以上。对位风险：对手场均创造的机会比本队场均放出的机会多0.15以上。",
    ),
]

TERMS: List[Tuple[str, str]] = [
    (
        "xG（预期进球）",
        "每次射门按位置、方式等估算出的进球概率。把一场比赛所有射门的 xG 加起来，就是“按机会质量该进几个球”。",
    ),
    ("NPxG", "不含点球的 xG。点球机会质量很高但偶然性大，去掉后更能反映运动战和定位球的真实创造力。"),
    ("NPxGA", "对手对本队打出的 NPxG，也就是本队“放给对手的机会”。越低说明防守越好。"),
    (
        "xGOT",
        "只统计射正的球，并考虑射门落点后的进球概率。xGOT 减去 xG 衡量“射得好不好”：机会一样，射得越刁钻数值越高。",
    ),
    ("xA（预期助攻）", "传球造出的射门机会值多少进球。传得越到位、接球人位置越好，数值越高。"),
    ("每90分钟", "把数据折算成“踢满一场”的量，方便比较出场时间不同的球员。"),
    (
        "胶着比分加权",
        "为了减少大比分“垃圾时间”数据的干扰：球员的十项每90分钟数据（预期进球、预期助攻、创造机会、推进传球、成功过人、丢失球权、被过、防守动作、争顶成功、造犯规）里，一场比赛分差不超过1球的时间占比越高，这场的权重越高，最低按三成计；传球成功率、评分、射术、在场影响不加权；球队的“胶着局面的机会净差”里，射门时分差不超过1球按全额，差2球按七成，差3球及以上按三成。",
    ),
    ("防守动作密度（近似逼抢）", "对手在自己半场每传多少脚球，本队才做出一次防守动作。数值越低说明防守动作越密。它算的是全场所有防守动作，被压着打的球队也会显得很密，所以只能近似反映逼抢，不等同于通行的 PPDA。"),
    ("平均评分", "数据商 FotMob 给球员每场比赛打的分，满分10分；报告里的“长期评分”“平均评分”是最近15场（单场出场至少45分钟）的平均值。"),
    ("雷达图上的项目", "护球＝很少丢球权；防被过＝防守时很少被对手带球过掉；少失误＝被过和丢球权加起来少；负荷状态＝近14天出场多不多。"),
    ("大名单出勤率", "球队的比赛里，他进入比赛大名单的场次占比。它不是出场率：进了大名单但没上场也算。"),
    ("绝佳机会", "数据商标记的、正常情况下应该打进的机会。"),
    ("门将的球队值和个人值", "球队的“门将扑救贡献”按全队所有比赛累计；门将卡片里的“扑救贡献”只累计他本人近期的出场。两者统计范围不同，不能相加核对。"),
    ("场地倾斜度", "双方在各自进攻半场的传球里本队占多少。高于50%说明比赛更多在对方半场进行。"),
    ("On-Off（在场影响）", "同一支球队，有他在场和没他在场时机会净差的差别。正数说明他在场球队整体更好。"),
    ("评分波动率", "评分的标准差除以平均分。数值越小越稳定；达到0.12说明状态起伏偏大。"),
    ("核心样本与小样本", "近期出场至少270分钟算核心样本，数据可当近期水平来读；不足270分钟算小样本，只能当线索。"),
    (
        "雷达图的0到100分",
        "每个指标按固定的上下限换算成0到100分，越靠外越好（“越低越好”的指标已经反过来）。这是统一刻度，不是联赛排名百分位。",
    ),
]


def metric_info(key: str, scope: str = "player") -> MetricInfo:
    tables = (TEAM_METRICS, TEAM_CONTEXT_METRICS, PLAYER_METRICS) if scope == "team" else (PLAYER_METRICS, TEAM_METRICS, TEAM_CONTEXT_METRICS)
    for table in tables:
        if key in table:
            return table[key]
    return MetricInfo(key, key, "", "neutral", "index")


def metric_label(key: str, scope: str = "player") -> str:
    return metric_info(key, scope).label


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def fmt_num(v: Any, digits: int = 2, signed: bool = False) -> str:
    """Format a number for humans; anything that is not a finite number is a dash."""
    if not is_number(v):
        return "—"
    f = float(v)
    text = f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"
    # "-0.00" reads as a typo.
    if float(text) == 0.0:
        text = f"{0:.{digits}f}"
    return text


def fmt_metric(key: str, v: Any, scope: str = "player", signed: bool = False) -> str:
    if not is_number(v):
        return "—"
    info = metric_info(key, scope)
    if info.kind == "pct":
        return fmt_num(v, info.digits, signed) + "%"
    if info.kind == "share":
        return fmt_num(float(v) * 100.0, info.digits, signed) + "%"
    return fmt_num(v, info.digits, signed)


def fmt_delta(key: str, a: Any, b: Any, scope: str = "player") -> str:
    """Signed difference a - b in the metric's own display unit."""
    if not (is_number(a) and is_number(b)):
        return "—"
    return fmt_metric(key, float(a) - float(b), scope, signed=True)


def delta_tone(key: str, a: Any, b: Any, scope: str = "player", eps: float = 1e-9) -> str:
    """"good" when a is better than b for this metric, "bad" when worse, "" when equal or unknown."""
    if not (is_number(a) and is_number(b)):
        return ""
    diff = float(a) - float(b)
    if abs(diff) <= eps:
        return ""
    better = metric_info(key, scope).better
    if better == "neutral":
        return ""
    improved = diff > 0 if better == "high" else diff < 0
    return "good" if improved else "bad"


def better_label(key: str, scope: str = "player") -> str:
    return {"high": "越高越好", "low": "越低越好"}.get(metric_info(key, scope).better, "")


def _band(v: Any, bands: Tuple[Tuple[float, str], ...]) -> str:
    if not is_number(v):
        return ""
    for lo, name in bands:
        if float(v) >= lo:
            return name
    return bands[-1][1]


def rating_band(v: Any) -> str:
    return _band(v, RATING_BANDS)


def confidence_band(v: Any) -> str:
    return _band(v, CONFIDENCE_BANDS)


def line_label(line: Any) -> str:
    return LINE_LABELS.get(str(line), str(line))


def load_label(code: Any) -> str:
    return LOAD_LABELS.get(str(code), "无记录")


def has_injury(tag: Any) -> bool:
    return str(tag or "None").strip() not in ("None", "", "none")


INJURY_LABELS = {
    "Knee problems": "膝伤",
    "Knee injury": "膝伤",
    "Hip flexor problems": "髋部肌肉伤",
    "Hamstring injury": "大腿后侧肌肉伤",
    "Hamstring strain": "大腿后侧肌肉拉伤",
    "Muscle injury": "肌肉伤",
    "Ankle surgery": "脚踝手术",
    "Ankle injury": "脚踝伤",
    "Knee surgery": "膝盖手术",
    "Back problems": "背部伤",
    "Back injury": "背部伤",
    "Heel injury": "脚跟伤",
    "Foot injury": "脚部伤",
    "Calf injury": "小腿肌肉伤",
    "Calf problems": "小腿肌肉伤",
    "Thigh problems": "大腿肌肉伤",
    "Thigh injury": "大腿肌肉伤",
    "Groin injury": "腹股沟伤",
    "Groin problems": "腹股沟伤",
    "Adductor injury": "内收肌伤",
    "Shoulder injury": "肩伤",
    "Cruciate ligament tear": "十字韧带撕裂",
    "Achilles tendon problems": "跟腱伤",
    "Meniscus injury": "半月板伤",
    "Concussion": "脑震荡",
    "Illness": "生病",
}
_MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}
_MONTH_PARTS = {"Early": "上旬", "Mid": "中旬", "Late": "下旬"}


def injury_label(tag: Any) -> str:
    """Chinese wording for a known injury tag; unknown tags keep the provider's text."""
    text = str(tag or "").strip()
    known = INJURY_LABELS.get(text)
    return f"{known}（{text}）" if known else text


def return_label(text: Any) -> str:
    """'Mid January 2027' -> '2027年1月中旬'; anything unrecognised keeps the provider's text."""
    raw = str(text or "").strip()
    if raw == "Back in training":
        return "已恢复训练"
    if raw == "About 1-2 weeks":
        return "约1到2周"
    parts = raw.split()
    if len(parts) == 3 and parts[0] in _MONTH_PARTS and parts[1] in _MONTHS and parts[2].isdigit():
        return f"{parts[2]}年{_MONTHS[parts[1]]}月{_MONTH_PARTS[parts[0]]}"
    return raw


def team_display(team: Optional[Dict[str, Any]], fallback: str = "") -> str:
    """Prefer the configured Chinese name; fall back to the data provider's name."""
    team = team or {}
    return str(team.get("team_name_zh") or team.get("team_name") or team.get("team_key") or fallback)
