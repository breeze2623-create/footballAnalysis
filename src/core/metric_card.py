"""Shared MetricCard contract: long / expected / actual / updated_long."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


PLAYER_METRIC_KEYS = [
    "rating_avg_15m",
    "gs_weighted_xg_p90",
    "gs_weighted_xa_p90",
    "chances_created_p90",
    "progression_passes_p90",
    "pass_acc_pct",
    "dribbles_succ_p90",
    "possession_lost_p90",
    "dribbled_past_p90",
    "def_actions_p90",
    "aerials_won_p90",
    "fouls_drawn_p90",
    "finishing_xgot_minus_xg",
    "on_off_npxg_diff_p90",
    "gk_goals_prevented",
    "consistency_cv",
    "cards_p90",
]

TEAM_METRIC_KEYS = [
    "bayesian_smoothed_npxg_pm",
    "bayesian_smoothed_npxga_pm",
    "opp_adjusted_attack_excess_pm",
    "opp_adjusted_defense_excess_pm",
    "finishing_xgot_minus_xg",
    "gk_goals_prevented_total",
    "avg_half_pitch_tilt",
    "avg_proxy_ppda",
]


# Rate-like metrics where 0 can be a real observation; ratings must never invent 0.
METRIC_KIND: Dict[str, str] = {
    "rating_avg_15m": "rating",
    "pass_acc_pct": "percentage",
    "finishing_xgot_minus_xg": "residual",
    "on_off_npxg_diff_p90": "residual",
    "gk_goals_prevented": "residual",
    "consistency_cv": "index",
    "bayesian_smoothed_npxg_pm": "rate",
    "bayesian_smoothed_npxga_pm": "rate",
    "opp_adjusted_attack_excess_pm": "residual",
    "opp_adjusted_defense_excess_pm": "residual",
    "gk_goals_prevented_total": "residual",
    "avg_half_pitch_tilt": "index",
    "avg_proxy_ppda": "index",
}


def metric_kind(key: str) -> str:
    if key in METRIC_KIND:
        return METRIC_KIND[key]
    if key.endswith("_p90") or key.endswith("_pm"):
        return "rate"
    return "raw"


@dataclass
class MetricValue:
    long: Optional[float] = None
    expected: Optional[float] = None
    actual: Optional[float] = None
    updated_long: Optional[float] = None
    unit: str = ""
    source_long: str = ""
    source_expected: str = ""
    source_actual: str = ""
    source_updated_long: str = ""
    missing_reason: str = ""
    match_minutes: Optional[float] = None
    kind: str = "raw"
    quality: str = "ok"  # ok | provisional | missing | not_observed

    def deltas(self) -> Dict[str, Optional[float]]:
        def _d(a: Optional[float], b: Optional[float]) -> Optional[float]:
            if a is None or b is None:
                return None
            return round(a - b, 4)

        return {
            "actual_minus_expected": _d(self.actual, self.expected),
            "updated_long_minus_long": _d(self.updated_long, self.long),
            "expected_minus_long": _d(self.expected, self.long),
        }

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["deltas"] = self.deltas()
        return d


@dataclass
class PlayerCard:
    player_name: str
    team_key: str
    team_name: str
    line: str
    window_mins: int = 0
    availability_squad_pct: float = 0.0
    confidence: float = 0.5
    sample_tier: str = "small_sample"  # core | small_sample
    current_tm_injury: str = "None"
    is_muscle_injury: bool = False
    load_light_14d: str = "UNKNOWN"
    mins_14d: int = 0
    metrics: Dict[str, MetricValue] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "player_name": self.player_name,
            "team_key": self.team_key,
            "team_name": self.team_name,
            "line": self.line,
            "window_mins": self.window_mins,
            "availability_squad_pct": self.availability_squad_pct,
            "confidence": round(self.confidence, 3),
            "sample_tier": self.sample_tier,
            "current_tm_injury": self.current_tm_injury,
            "is_muscle_injury": self.is_muscle_injury,
            "load_light_14d": self.load_light_14d,
            "mins_14d": self.mins_14d,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "notes": self.notes,
        }


@dataclass
class TeamCard:
    team_key: str
    team_name: str
    matches_with_xg: int = 0
    imputed_cup_matches: int = 0
    metrics: Dict[str, MetricValue] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)
    team_name_zh: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "team_key": self.team_key,
            "team_name": self.team_name,
            "team_name_zh": self.team_name_zh or self.team_name,
            "matches_with_xg": self.matches_with_xg,
            "imputed_cup_matches": self.imputed_cup_matches,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "provenance": self.provenance,
        }


def _safe_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_team_report(team_key: str, outputs_dir: str = "outputs") -> Dict[str, Any]:
    from pathlib import Path
    import json

    path = Path(outputs_dir) / f"{team_key}_report.json"
    if not path.exists():
        raise FileNotFoundError(f"缺少球队报告：{path}（请先 analyze --team {team_key}）")
    return json.loads(path.read_text(encoding="utf-8"))


def team_display_name(team_key: str, fallback: str = "", config_dir: str = "config") -> str:
    """Reader-facing team name from config (``team_name_zh``); falls back to the data name."""
    from pathlib import Path
    import json

    path = Path(config_dir) / f"{team_key}.json"
    if path.exists():
        try:
            name = json.loads(path.read_text(encoding="utf-8")).get("team_name_zh")
        except (OSError, ValueError):
            name = None
        if isinstance(name, str) and name.strip():
            return name.strip()
    return fallback or team_key


def build_team_card(team_key: str, report: Optional[Dict[str, Any]] = None, outputs_dir: str = "outputs") -> TeamCard:
    report = report or load_team_report(team_key, outputs_dir)
    e1 = report["engine1"]["team_engine1"]
    metrics: Dict[str, MetricValue] = {}
    for k in TEAM_METRIC_KEYS:
        if k in e1:
            metrics[k] = MetricValue(
                long=_safe_float(e1.get(k)),
                unit="per_match" if "pm" in k or k.endswith("_total") else "index",
                source_long=f"outputs/{team_key}_report.json:engine1.team_engine1.{k}",
            )
    return TeamCard(
        team_key=team_key,
        team_name=report.get("team", team_key),
        team_name_zh=team_display_name(team_key, report.get("team", team_key)),
        matches_with_xg=int(e1.get("matches_with_xg", 0)),
        imputed_cup_matches=int(e1.get("imputed_cup_matches", 0)),
        metrics=metrics,
        provenance={
            "report_path": f"outputs/{team_key}_report.json",
            "engine2_as_of_utc": report.get("engine2", {}).get("as_of_utc"),
            "upcoming": report.get("engine2", {}).get("upcoming_schedule", {}),
        },
    )


def _workload_map(report: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for row in report.get("engine2", {}).get("player_14d_workload_board", []) or []:
        out[str(row["player_name"])] = row
    return out


def _player_confidence(p: Dict[str, Any], mins_14d: int, injured: bool) -> float:
    mins = int(p.get("window_mins", 0))
    conf = 0.35
    if mins >= 270:
        conf = 0.7
    if mins >= 600:
        conf = 0.82
    if mins >= 900:
        conf = 0.9
    cv = p.get("consistency_cv")
    if cv is not None and float(cv) > 0.12:
        conf -= 0.08
    if mins_14d >= 315:
        conf -= 0.08
    elif mins_14d >= 225:
        conf -= 0.04
    if injured:
        conf -= 0.12
    return max(0.15, min(0.95, round(conf, 3)))


def iter_player_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for p in report.get("engine1", {}).get("core_players_by_9dims", []) or []:
        q = dict(p)
        q["_sample_tier"] = "core"
        rows.append(q)
    for p in report.get("engine1", {}).get("small_sample_watch", []) or []:
        q = dict(p)
        q["_sample_tier"] = "small_sample"
        rows.append(q)
    return rows


def build_player_card(
    team_key: str,
    player_row: Dict[str, Any],
    report: Dict[str, Any],
    expected_overrides: Optional[Dict[str, float]] = None,
    actual_overrides: Optional[Dict[str, float]] = None,
    updated_long_row: Optional[Dict[str, Any]] = None,
) -> PlayerCard:
    wl = _workload_map(report).get(player_row["player_name"], {})
    injured = bool(player_row.get("is_muscle_injury")) or str(player_row.get("current_tm_injury", "None")) not in ("None", "", "none")
    mins_14d = int(wl.get("mins_14d", 0) or 0)
    metrics: Dict[str, MetricValue] = {}
    for k in PLAYER_METRIC_KEYS:
        if k not in player_row and not (updated_long_row and k in updated_long_row):
            continue
        long_v = _safe_float(player_row.get(k))
        upd_v = _safe_float((updated_long_row or {}).get(k)) if updated_long_row else None
        exp_v = None
        if expected_overrides and k in expected_overrides:
            exp_v = expected_overrides[k]
        act_v = None
        if actual_overrides and k in actual_overrides:
            act_v = actual_overrides[k]
        missing_reason = ""
        quality = "ok"
        # Ratings: missing ≠ 0.0 (engine1 sometimes stores absent as literal zero).
        if k == "rating_avg_15m":
            if long_v is not None and (long_v <= 0.0 or long_v > 10.0):
                long_v = None
                missing_reason = "noncredible_long_rating"
                quality = "missing"
            if act_v is not None and (act_v <= 0.0 or act_v > 10.0):
                act_v = None
            if upd_v is not None and (upd_v <= 0.0 or upd_v > 10.0):
                upd_v = None
        # Skip empty shells that only create validation noise.
        if long_v is None and exp_v is None and act_v is None and upd_v is None:
            continue
        kind = metric_kind(k)
        tier = str(player_row.get("_sample_tier", "small_sample"))
        pname = str(player_row["player_name"])
        if k.endswith("_p90"):
            unit = "p90"
        elif k == "pass_acc_pct":
            unit = "pct"
        elif k == "rating_avg_15m":
            unit = "rating_0_10"
        else:
            unit = "raw"
        source_long = (
            f"outputs/{team_key}_report.json:engine1."
            f"{'core_players_by_9dims' if tier == 'core' else 'small_sample_watch'}"
            f"[player_name={pname}].{k}"
            if long_v is not None
            else ""
        )
        if long_v is None and not missing_reason:
            missing_reason = "absent_in_engine1_row"
            quality = "missing"
        metrics[k] = MetricValue(
            long=long_v,
            expected=exp_v,
            actual=act_v,
            updated_long=upd_v,
            unit=unit,
            source_long=source_long,
            source_expected="src.core.expectancy" if exp_v is not None else "",
            source_actual="match_snapshot" if act_v is not None else "",
            source_updated_long="minute_weighted_blend" if upd_v is not None else "",
            kind=kind,
            quality=quality,
            missing_reason=missing_reason,
        )

    return PlayerCard(
        player_name=str(player_row["player_name"]),
        team_key=team_key,
        team_name=report.get("team", team_key),
        line=str(player_row.get("line", "MID")),
        window_mins=int(player_row.get("window_mins", 0) or 0),
        availability_squad_pct=float(player_row.get("availability_squad_pct", 0) or 0),
        confidence=_player_confidence(player_row, mins_14d, injured),
        sample_tier=str(player_row.get("_sample_tier", "small_sample")),
        current_tm_injury=str(player_row.get("current_tm_injury", "None")),
        is_muscle_injury=bool(player_row.get("is_muscle_injury")),
        load_light_14d=str(wl.get("load_light", "UNKNOWN")),
        mins_14d=mins_14d,
        metrics=metrics,
    )


def build_roster_cards(team_key: str, outputs_dir: str = "outputs") -> List[PlayerCard]:
    report = load_team_report(team_key, outputs_dir)
    return [build_player_card(team_key, row, report) for row in iter_player_rows(report)]


def find_player_card(team_key: str, player_name: str, outputs_dir: str = "outputs") -> PlayerCard:
    report = load_team_report(team_key, outputs_dir)
    name_l = player_name.strip().lower()
    for row in iter_player_rows(report):
        if str(row["player_name"]).lower() == name_l or name_l in str(row["player_name"]).lower():
            return build_player_card(team_key, row, report)
    raise KeyError(f"未在 {team_key} 报告中找到球员：{player_name}")
