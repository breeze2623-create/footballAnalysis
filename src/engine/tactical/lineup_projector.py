from __future__ import annotations

from collections import Counter
from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.common.math_utils import clamp
from src.contracts.engine_protocol import ConfidenceTier, FactorContribution, FactorDomain
from src.engine.context.schedule_conservation import compute_injury_excluded_start_share
from src.engine.ml_readiness.constants import ROLE_METABOLIC_WEIGHT
from src.engine.ml_readiness.physiology import age_recovery_tau_days
from src.engine.ml_readiness.rl_policy import ACTION_NOMINAL_MINS, RL_ACTIONS
from src.engine.tactical.environment import classify_competition_tier
from src.storage.repositories import StorageFacade


# Mapping from FotMob positionIdsDesc tokens to our 6 physiological/tactical role families
_POS_TOKEN_TO_ROLE: Dict[str, str] = {
    "GK": "GK",
    "CB": "CB",
    "LCB": "CB",
    "RCB": "CB",
    "SW": "CB",
    "LB": "WB_FB",
    "RB": "WB_FB",
    "LWB": "WB_FB",
    "RWB": "WB_FB",
    "WB": "WB_FB",
    "DM": "CM_DM",
    "CDM": "CM_DM",
    "CM": "CM_DM",
    "LCM": "CM_DM",
    "RCM": "CM_DM",
    "LM": "WB_FB",
    "RM": "WB_FB",
    "CAM": "AM_W",
    "AM": "AM_W",
    "LAM": "AM_W",
    "RAM": "AM_W",
    "LW": "AM_W",
    "RW": "AM_W",
    "SS": "AM_W",
    "ST": "ST",
    "CF": "ST",
}

_ROLE_COMPAT_MATRIX: Dict[str, Dict[str, float]] = {
    "GK": {"GK": 1.0},
    "CB": {"CB": 1.0, "WB_FB": 0.45, "CM_DM": 0.30, "AM_W": -0.60, "ST": -0.90},
    "WB_FB": {"WB_FB": 1.0, "AM_W": 0.65, "CB": 0.40, "CM_DM": 0.45, "ST": -0.35},
    "CM_DM": {"CM_DM": 1.0, "AM_W": 0.65, "WB_FB": 0.40, "CB": 0.30, "ST": -0.45},
    "AM_W": {"AM_W": 1.0, "ST": 0.72, "CM_DM": 0.60, "WB_FB": 0.50, "CB": -0.75},
    "ST": {"ST": 1.0, "AM_W": 0.75, "CM_DM": -0.15, "WB_FB": -0.30, "CB": -0.95},
}


def _parse_pos_tokens(pos_desc: str) -> List[str]:
    if not pos_desc:
        return []
    return [tok.strip().upper() for tok in str(pos_desc).split(",") if tok.strip()]


def _infer_roles_from_pos_desc(pos_desc: str, fallback_role: str = "") -> List[str]:
    roles: List[str] = []
    for tok in _parse_pos_tokens(pos_desc):
        r = _POS_TOKEN_TO_ROLE.get(tok)
        if r and r not in roles:
            roles.append(r)
        # LM/RM players can also cover AM_W cleanly
        if tok in ("LM", "RM") and "AM_W" not in roles:
            roles.append("AM_W")
    if fallback_role and fallback_role not in roles:
        roles.append(fallback_role)
    return roles


def _label_slot_geometry(
    idx_in_band: int,
    band_size: int,
    band_idx: int,
    n_bands: int,
    avg_x: float,
    avg_y: float,
    back_count: int,
) -> Tuple[str, str, str]:
    """
    Assign semantic tactical slot code, expected 6-tier role, and 4-line group purely from
    empirical 2D (x, y) geometry and band topology (zero hardcoded formation lookup table).
    """
    # Back line (band_idx == 0 among outfielders)
    if band_idx == 0:
        if band_size == 3:
            codes = ["LCB", "CCB", "RCB"]
            return codes[idx_in_band], "CB", "DEF"
        if band_size == 4:
            codes = ["LB", "LCB", "RCB", "RB"]
            role = "WB_FB" if idx_in_band in (0, 3) else "CB"
            return codes[idx_in_band], role, "DEF"
        if band_size >= 5:
            if idx_in_band == 0:
                return "LWB", "WB_FB", "DEF"
            if idx_in_band == band_size - 1:
                return "RWB", "WB_FB", "DEF"
            mid_codes = ["LCB", "CCB", "RCB"]
            return mid_codes[min(idx_in_band - 1, 2)], "CB", "DEF"
        return f"CB{idx_in_band + 1}", "CB", "DEF"

    # Front line (highest x band)
    if band_idx == n_bands - 1:
        if band_size == 1:
            return "ST", "ST", "FWD"
        if band_size == 2:
            return ("LST" if idx_in_band == 0 else "RST"), "ST", "FWD"
        if band_size == 3:
            if idx_in_band == 0:
                return "LW", "AM_W", "FWD"
            if idx_in_band == 1:
                return "ST", "ST", "FWD"
            return "RW", "AM_W", "FWD"
        return f"FW{idx_in_band + 1}", "AM_W", "FWD"

    # Intermediate midfield / wingback / attacking-midfield bands
    is_upper_mid = (band_idx == n_bands - 2 and n_bands >= 4) or (avg_x >= 0.62)
    if is_upper_mid:
        if band_size == 1:
            return "CAM", "AM_W", "MID"
        if band_size == 2:
            return ("LAM" if idx_in_band == 0 else "RAM"), "AM_W", "MID"
        if band_size == 3:
            codes = ["LAM", "CAM", "RAM"]
            return codes[idx_in_band], "AM_W", "MID"
        return f"AM{idx_in_band + 1}", "AM_W", "MID"

    # Lower / central midfield band
    is_wide_left = (idx_in_band == 0 and (avg_y <= 0.24 or band_size >= 4))
    is_wide_right = (idx_in_band == band_size - 1 and (avg_y >= 0.76 or band_size >= 4))
    if is_wide_left:
        return ("LWB", "WB_FB", "DEF") if back_count == 3 else ("LM", "AM_W", "MID")
    if is_wide_right:
        return ("RWB", "WB_FB", "DEF") if back_count == 3 else ("RM", "AM_W", "MID")

    if band_size == 1:
        return "CDM", "CM_DM", "MID"
    if band_size == 2:
        return ("LCM" if idx_in_band == 0 else "RCM"), "CM_DM", "MID"
    if band_size == 3:
        codes = ["LCM", "CDM", "RCM"]
        return codes[idx_in_band], "CM_DM", "MID"
    if band_size == 4:
        # Interior two of a 4-man midfield
        return ("LCM" if idx_in_band == 1 else "RCM"), "CM_DM", "MID"
    return f"CM{idx_in_band}", "CM_DM", "MID"


def _build_geometric_slots_from_digits(formation: str) -> List[Dict[str, Any]]:
    """Pure mathematical geometry generator for any digit-delimited formation (e.g. '3-4-2-1', '4-2-3-1')."""
    parts = [int(p) for p in str(formation or "4-3-3").strip().split("-") if p.isdigit()]
    if not parts or sum(parts) != 10:
        parts = [4, 3, 3]
    back_count = parts[0]
    n_bands = len(parts)
    x_positions = np.linspace(0.26, 0.86, n_bands) if n_bands > 1 else np.array([0.55])

    slots: List[Dict[str, Any]] = [
        {
            "slot_idx": 0,
            "slot_code": "GK",
            "expected_role": "GK",
            "line_group": "GK",
            "centroid_x": 0.08,
            "centroid_y": 0.50,
        }
    ]
    s_idx = 1
    for b_idx, cnt in enumerate(parts):
        bx = float(x_positions[b_idx])
        ys = [0.50] if cnt == 1 else list(np.linspace(0.14, 0.86, cnt))
        for j, by in enumerate(ys):
            code, role, line = _label_slot_geometry(j, cnt, b_idx, n_bands, bx, float(by), back_count)
            slots.append(
                {
                    "slot_idx": s_idx,
                    "slot_code": code,
                    "expected_role": role,
                    "line_group": line,
                    "centroid_x": round(bx, 3),
                    "centroid_y": round(float(by), 3),
                }
            )
            s_idx += 1
    return slots


def _learn_empirical_2d_slots(
    starters_df: pd.DataFrame,
    target_formation: str,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Learn the active coach's 11 empirical 2D (x, y) tactical slots directly from recent starting lineups.
    Clusters horizontal bands via x-gaps and labels left-to-right within each band via y-coordinates.
    """
    if starters_df is None or starters_df.empty:
        return _build_geometric_slots_from_digits(target_formation), "geometric_fallback"

    df = starters_df.copy()
    if target_formation:
        f_sub = df[df["formation"].astype(str).str.strip() == str(target_formation).strip()]
        if f_sub["match_id"].nunique() >= 2:
            df = f_sub

    # Collect per-match 10 outfield (x, y) sorted cleanly
    valid_match_coords: List[List[Tuple[float, float]]] = []
    match_formations: List[str] = []
    for mid, grp in df.groupby("match_id"):
        gks = grp[(grp["position_line"] == "GK") | (grp["tactical_role"] == "GK")]
        outf = grp[~grp.index.isin(gks.index)]
        if len(outf) != 10:
            continue
        xs = outf["pos_x"].astype(float).tolist()
        ys = outf["pos_y"].astype(float).tolist()
        if sum(1 for x in xs if x > 0.01) < 8:
            continue
        # Sort consistently by quantized x band then y (left-to-right)
        pts = sorted(zip(xs, ys), key=lambda p: (round(p[0], 1), p[1]))
        valid_match_coords.append(pts)
        f_val = str(grp.iloc[0].get("formation") or "").strip()
        if f_val:
            match_formations.append(f_val)

    if len(valid_match_coords) < 2:
        return _build_geometric_slots_from_digits(target_formation), "geometric_fallback"

    eff_form = target_formation or (Counter(match_formations).most_common(1)[0][0] if match_formations else "4-3-3")
    parts = [int(p) for p in eff_form.split("-") if p.isdigit()]
    if not parts or sum(parts) != 10:
        # Infer bands dynamically by 1D x-gap clustering on averaged coordinates
        arr = np.array(valid_match_coords, dtype=float)
        mean_pts = sorted([(float(arr[:, i, 0].mean()), float(arr[:, i, 1].mean())) for i in range(10)], key=lambda p: p[0])
        bands: List[List[Tuple[float, float]]] = [[mean_pts[0]]]
        for pt in mean_pts[1:]:
            if pt[0] - bands[-1][-1][0] > 0.11:
                bands.append([pt])
            else:
                bands[-1].append(pt)
        parts = [len(b) for b in bands]
    else:
        # Group each match's 10 outfielders strictly into the formation's band sizes (sorted by x, then y within band)
        band_acc: List[List[Tuple[float, float]]] = [[] for _ in range(10)]
        for pts in valid_match_coords:
            by_x = sorted(pts, key=lambda p: p[0])
            cursor = 0
            slot_i = 0
            for b_cnt in parts:
                chunk = sorted(by_x[cursor : cursor + b_cnt], key=lambda p: p[1])
                for pt in chunk:
                    band_acc[slot_i].append(pt)
                    slot_i += 1
                cursor += b_cnt
        bands = []
        cursor = 0
        for b_cnt in parts:
            b_list = []
            for j in range(b_cnt):
                coords = band_acc[cursor + j]
                mx = float(np.mean([c[0] for c in coords]))
                my = float(np.mean([c[1] for c in coords]))
                b_list.append((mx, my))
            bands.append(b_list)
            cursor += b_cnt

    back_count = parts[0] if parts else 4
    n_bands = len(bands)
    slots: List[Dict[str, Any]] = [
        {
            "slot_idx": 0,
            "slot_code": "GK",
            "expected_role": "GK",
            "line_group": "GK",
            "centroid_x": 0.08,
            "centroid_y": 0.50,
        }
    ]
    s_idx = 1
    used_codes: Counter = Counter()
    for b_idx, b_pts in enumerate(bands):
        b_sorted = sorted(b_pts, key=lambda p: p[1])
        b_cnt = len(b_sorted)
        for j, (mx, my) in enumerate(b_sorted):
            code, role, line = _label_slot_geometry(j, b_cnt, b_idx, n_bands, mx, my, back_count)
            used_codes[code] += 1
            if used_codes[code] > 1:
                code = f"{code}{used_codes[code]}"
            slots.append(
                {
                    "slot_idx": s_idx,
                    "slot_code": code,
                    "expected_role": role,
                    "line_group": line,
                    "centroid_x": round(mx, 3),
                    "centroid_y": round(my, 3),
                }
            )
            s_idx += 1

    return slots, f"empirical_2d_coords(n={len(valid_match_coords)})"


def _norm_player_name(name: Any) -> str:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().strip().split())


def _collapse_comp_tier(raw_tier: str) -> str:
    t = str(raw_tier or "").upper().strip()
    if t == "DOMESTIC_LEAGUE":
        return "DOMESTIC_LEAGUE"
    if t == "UEFA_CHAMPIONS_LEAGUE":
        return "UEFA_CHAMPIONS_LEAGUE"
    return "SECONDARY_OR_DOMESTIC_CUP"


def _compute_role_compat(slot: Dict[str, Any], cand: Dict[str, Any]) -> float:
    is_gk_slot = slot["expected_role"] == "GK"
    is_gk_cand = (cand["tactical_role"] == "GK") or (cand["position_line"] == "GK")
    if is_gk_slot and not is_gk_cand:
        return -1.0
    if (not is_gk_slot) and is_gk_cand:
        return -1.0
    exp_role = slot["expected_role"]
    compat_row = _ROLE_COMPAT_MATRIX.get(exp_role, {})
    role_compat = compat_row.get(cand["tactical_role"], -0.25)
    for alt_r in cand.get("eligible_roles") or []:
        alt_c = compat_row.get(alt_r, -0.25)
        if alt_c > role_compat:
            role_compat = max(role_compat, alt_c * 0.92)
    return float(role_compat)


def _is_qualified_senior_backup(
    slot: Dict[str, Any],
    cand: Dict[str, Any],
    assigned_pid: int,
    used_pids: set[int],
) -> bool:
    """Formal senior bench-depth guard shared between slot rotation gating and Gate 13."""
    pid = int(cand["player_id"])
    if pid == int(assigned_pid) or pid in used_pids:
        return False
    if _compute_role_compat(slot, cand) < 0.65:
        return False
    return bool(
        int(cand.get("sample_matches") or 0) >= 2
        or float(cand.get("season_mins") or 0.0) >= 90.0
        or int(cand.get("target_tier_starts") or 0) >= 1
    )


def _solve_hungarian_xi(
    slots: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    rotation_propensity: float = 0.0,
    apply_rotation_discount: bool = True,
    use_comp_tier: bool = False,
    target_tier: str = "DOMESTIC_LEAGUE",
    cup_rot_delta: float = 0.0,
    n_tier_team_matches: int = 0,
    has_cup_gk_rotation: bool = False,
    slot_has_backup: Optional[Dict[str, bool]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Solve exact global 1-to-1 optimal assignment of 11 slots to available players via Hungarian algorithm.
    Returns (assigned_xi, unassigned_bench).
    """
    backup_map = slot_has_backup or {}
    if len(candidates) < len(slots):
        assigned = []
        used = set()
        for sl in slots:
            best_c = None
            best_sc = -1e9
            for c in candidates:
                if c["player_id"] in used:
                    continue
                sc = _pair_affinity_score(
                    sl,
                    c,
                    rotation_propensity=rotation_propensity,
                    apply_rotation_discount=apply_rotation_discount,
                    use_comp_tier=use_comp_tier,
                    target_tier=target_tier,
                    cup_rot_delta=cup_rot_delta,
                    n_tier_team_matches=n_tier_team_matches,
                    has_cup_gk_rotation=has_cup_gk_rotation,
                    slot_has_backup=bool(backup_map.get(str(sl["slot_code"]), False)),
                )
                if sc > best_sc:
                    best_sc = sc
                    best_c = c
            if best_c is not None:
                used.add(best_c["player_id"])
                assigned.append((sl, best_c, best_sc))
        xi_rows = [
            _format_slot_assignment(
                sl,
                c,
                sc,
                candidates,
                used,
                rotation_propensity=rotation_propensity if apply_rotation_discount else 0.0,
                use_comp_tier=use_comp_tier,
                best_bench_score=sc - 12.0,
            )
            for sl, c, sc in assigned
        ]
        bench = [c for c in candidates if c["player_id"] not in used]
        return xi_rows, bench

    n_slots = len(slots)
    n_cands = len(candidates)
    score_mat = np.zeros((n_slots, n_cands), dtype=float)
    for i, sl in enumerate(slots):
        sl_bk = bool(backup_map.get(str(sl["slot_code"]), False))
        for j, c in enumerate(candidates):
            score_mat[i, j] = _pair_affinity_score(
                sl,
                c,
                rotation_propensity=rotation_propensity,
                apply_rotation_discount=apply_rotation_discount,
                use_comp_tier=use_comp_tier,
                target_tier=target_tier,
                cup_rot_delta=cup_rot_delta,
                n_tier_team_matches=n_tier_team_matches,
                has_cup_gk_rotation=has_cup_gk_rotation,
                slot_has_backup=sl_bk,
            )

    row_ind, col_ind = linear_sum_assignment(-score_mat)
    used_pids = {candidates[c_idx]["player_id"] for c_idx in col_ind}
    xi_rows: List[Dict[str, Any]] = []
    for r_idx, c_idx in sorted(zip(row_ind, col_ind), key=lambda x: x[0]):
        sl = slots[r_idx]
        cand = candidates[c_idx]
        sc = float(score_mat[r_idx, c_idx])
        # Positional safety filter: backups MUST have role_compat >= 0.25 (zero wingers listed as CB backup!)
        alt_bench = [
            (float(score_mat[r_idx, j]), candidates[j])
            for j in range(n_cands)
            if j != c_idx
            and candidates[j]["player_id"] not in used_pids
            and _compute_role_compat(sl, candidates[j]) >= 0.25
            and float(score_mat[r_idx, j]) > -80.0
        ]
        alt_xi = [
            (float(score_mat[r_idx, j]), candidates[j])
            for j in range(n_cands)
            if j != c_idx
            and candidates[j]["player_id"] in used_pids
            and _compute_role_compat(sl, candidates[j]) >= 0.25
            and float(score_mat[r_idx, j]) > -80.0
        ]
        alt_bench.sort(key=lambda x: -x[0])
        alt_xi.sort(key=lambda x: -x[0])
        chosen_alts = (alt_bench[:2] + alt_xi)[:2]
        best_bench_sc = alt_bench[0][0] if alt_bench else (sc - 14.0)
        backups = [
            {
                "player_id": int(a[1]["player_id"]),
                "player_name": str(a[1]["player_name"]),
                "fit_score": round(a[0], 2),
                "role_compat": round(_compute_role_compat(sl, a[1]), 2),
                "in_xi_elsewhere": a[1]["player_id"] in used_pids,
            }
            for a in chosen_alts
        ]
        xi_rows.append(
            _format_slot_assignment(
                sl,
                cand,
                sc,
                candidates,
                used_pids,
                backups=backups,
                rotation_propensity=rotation_propensity if apply_rotation_discount else 0.0,
                use_comp_tier=use_comp_tier,
                best_bench_score=best_bench_sc,
            )
        )

    bench = [c for c in candidates if c["player_id"] not in used_pids]
    bench.sort(key=lambda c: (-c["recent_start_affinity"], -c["quality_score"], -c["readiness_score"]))
    return xi_rows, bench


def _pair_affinity_score(
    slot: Dict[str, Any],
    cand: Dict[str, Any],
    rotation_propensity: float,
    apply_rotation_discount: bool,
    use_comp_tier: bool = False,
    target_tier: str = "DOMESTIC_LEAGUE",
    cup_rot_delta: float = 0.0,
    n_tier_team_matches: int = 0,
    has_cup_gk_rotation: bool = False,
    slot_has_backup: bool = False,
) -> float:
    """Pure mathematical compatibility score between a tactical slot and a player candidate."""
    is_gk_slot = slot["expected_role"] == "GK"
    is_gk_cand = (cand["tactical_role"] == "GK") or (cand["position_line"] == "GK")
    if is_gk_slot and not is_gk_cand:
        return -1000.0
    if (not is_gk_slot) and is_gk_cand:
        return -1000.0

    # 1. Role & multi-position compatibility with hard positional safety guard for role_compat < 0
    role_compat = _compute_role_compat(slot, cand)
    pos_tokens = cand.get("pos_tokens") or []
    slot_code = str(slot["slot_code"])
    exact_token_bonus = 4.0 if (slot_code in pos_tokens) else 0.0
    if not exact_token_bonus and slot_code in ("LCB", "CCB", "RCB") and "CB" in pos_tokens:
        exact_token_bonus = 3.0
    if not exact_token_bonus and slot_code in ("LCM", "RCM") and "CM" in pos_tokens:
        exact_token_bonus = 2.5
    if not exact_token_bonus and slot_code in ("LAM", "RAM") and any(t in pos_tokens for t in ("CAM", "LW", "RW", "AM")):
        exact_token_bonus = 2.0
    if not exact_token_bonus and slot_code in ("LWB", "LB") and any(t in pos_tokens for t in ("LB", "LWB", "LM")):
        exact_token_bonus = 3.5
    if not exact_token_bonus and slot_code in ("RWB", "RB") and any(t in pos_tokens for t in ("RB", "RWB", "RM")):
        exact_token_bonus = 3.5

    if role_compat < 0.0:
        role_pts = -110.0 + 40.0 * role_compat
    else:
        role_pts = 28.0 * role_compat - (16.0 if role_compat <= 0.50 else 0.0) + exact_token_bonus

    # 2. Spatial 2D (x, y) distance affinity (0 .. +18) when player has historical starting coordinates
    spatial_pts = 0.0
    if (not is_gk_slot) and cand["avg_pos_x"] > 0.05:
        dx = abs(cand["avg_pos_x"] - float(slot["centroid_x"]))
        dy = abs(cand["avg_pos_y"] - float(slot["centroid_y"]))
        dist = math.sqrt((1.25 * dx) ** 2 + (1.10 * dy) ** 2)
        spatial_pts = clamp(18.0 - 30.0 * dist, -14.0, 18.0)

    # 3. Competition-stratified start affinity (blended with recent all-comps affinity when active)
    rec_aff = float(cand["recent_start_affinity"])
    tier_aff = float(cand.get("comp_tier_start_affinity", rec_aff))
    eff_aff = rec_aff
    if use_comp_tier and target_tier == "SECONDARY_OR_DOMESTIC_CUP" and n_tier_team_matches >= 2:
        if is_gk_slot:
            if has_cup_gk_rotation:
                eff_aff = 0.25 * rec_aff + 0.75 * tier_aff
        elif cup_rot_delta >= 0.12 or rotation_propensity >= 0.50:
            w_tier = clamp(0.45 + 0.45 * rotation_propensity + 0.35 * max(0.0, cup_rot_delta), 0.45, 0.85)
            eff_aff = (1.0 - w_tier) * rec_aff + w_tier * tier_aff
    elif use_comp_tier and target_tier == "DOMESTIC_LEAGUE" and n_tier_team_matches >= 3 and not is_gk_slot:
        lg_aff = float(cand.get("league_tier_affinity", tier_aff))
        eff_aff = 0.50 * rec_aff + 0.50 * lg_aff

    recency_pts = 34.0 * eff_aff
    if cand["sample_matches"] == 0:
        recency_pts -= 18.0
    elif cand["recent_app_count_5"] == 0 and int(cand.get("target_tier_starts") or 0) == 0:
        recency_pts -= 10.0

    # 4. Quality & value prior (0 .. +16)
    quality_pts = float(cand["quality_score"])

    # 5. Readiness & sandwich league-core protection coupling
    rd = float(cand["readiness_score"])
    if is_gk_slot:
        # GK exempt from physical sandwich rotation (only cup GK tier affinity rotates GK)
        readiness_pts = clamp((rd - 65.0) * 0.12, -4.0, 4.0)
    else:
        readiness_pts = clamp((rd - 68.0) * 0.22, -8.0, 6.0)
        if cand["risk_tier"] == "RED_HIGH_RISK":
            readiness_pts -= 9.0
        elif cand["quadrant"] == "Q3_FATIGUE_COLLAPSE":
            readiness_pts -= 8.0

        # Sandwich league-core protection (gated on qualified senior backup availability in this slot!)
        if apply_rotation_discount and rotation_propensity >= 0.35 and slot_has_backup:
            lg_share = float(cand.get("league_start_share", rec_aff))
            atl = float(cand.get("atl_eq") or 0.0)
            eq28 = float(cand.get("eq_mins_28d") or 0.0)
            m14 = float(cand.get("raw_mins_14d") or 0.0)
            age = int(cand.get("age") or 26)
            age_mult = 1.0 + clamp((age - 28.0) / 14.0, 0.0, 0.55)
            load_factor = clamp(
                (atl / 95.0) * 0.55 + (eq28 / 420.0) * 0.35 + (m14 / 220.0) * 0.35,
                0.0,
                1.60,
            )
            if cand["quadrant"] == "Q2_OVERLOAD_RISK":
                load_factor += 0.65
            # Cup regulars (high target_tier_start_rate) are protected against being rotated out of cup games
            cup_regular_relief = 1.0
            if target_tier == "SECONDARY_OR_DOMESTIC_CUP" and int(cand.get("target_tier_eligible") or 0) >= 2:
                cup_rate = float(cand.get("target_tier_start_rate") or 0.0)
                if cup_rate >= 0.60 and lg_share <= 0.65:
                    cup_regular_relief = 0.25
                elif cup_rate <= 0.25 and lg_share >= 0.55:
                    cup_regular_relief = 1.35
            league_protection_pressure = lg_share * (0.40 + 0.85 * load_factor * age_mult) * cup_regular_relief
            readiness_pts -= rotation_propensity * 22.0 * league_protection_pressure

    return round(role_pts + spatial_pts + recency_pts + quality_pts + readiness_pts, 3)


def _format_slot_assignment(
    slot: Dict[str, Any],
    cand: Dict[str, Any],
    score: float,
    all_cands: List[Dict[str, Any]],
    used_pids: set[int],
    backups: Optional[List[Dict[str, Any]]] = None,
    rotation_propensity: float = 0.0,
    use_comp_tier: bool = False,
    best_bench_score: Optional[float] = None,
) -> Dict[str, Any]:
    # Logistic margin + rotation temperature p_start calibration (clamped strictly to [0.35, 0.95])
    margin = float(score - best_bench_score) if best_bench_score is not None else 12.0
    t_rot = 10.0 + 12.0 * clamp(float(rotation_propensity), 0.0, 1.0)
    p_margin = 1.0 / (1.0 + math.exp(-clamp(margin / t_rot, -6.0, 6.0)))
    eff_aff = float(cand.get("comp_tier_start_affinity", cand["recent_start_affinity"])) if use_comp_tier else float(cand["recent_start_affinity"])
    raw_p = 0.55 * p_margin + 0.45 * clamp(0.45 + 0.50 * eff_aff, 0.35, 0.95)
    if slot["expected_role"] == "GK":
        raw_p = max(raw_p, 0.78 if rotation_propensity >= 0.50 else 0.88)
    elif cand["quadrant"] == "Q2_OVERLOAD_RISK":
        raw_p -= 0.05
    p_start = round(clamp(raw_p, 0.35, 0.95), 2)

    is_gk = slot["expected_role"] == "GK"
    if is_gk:
        exp_mins = 90
    elif cand["quadrant"] == "Q2_OVERLOAD_RISK":
        exp_mins = 63
    elif cand["risk_tier"] == "RED_HIGH_RISK":
        exp_mins = 60
    else:
        exp_mins = 90

    return {
        "slot_idx": int(slot["slot_idx"]),
        "slot_code": str(slot["slot_code"]),
        "expected_role": str(slot["expected_role"]),
        "line_group": str(slot["line_group"]),
        "slot_x": float(slot["centroid_x"]),
        "slot_y": float(slot["centroid_y"]),
        "player_id": int(cand["player_id"]),
        "player_name": str(cand["player_name"]),
        "position_line": str(cand["position_line"]),
        "tactical_role": str(cand["tactical_role"]),
        "position_ids_desc": str(cand.get("position_ids_desc") or ""),
        "role_compat": round(float(_compute_role_compat(slot, cand)), 2),
        "p_start": p_start,
        "expected_mins": exp_mins,
        "assignment_score": round(score, 2),
        "recent_start_affinity": round(float(cand["recent_start_affinity"]), 3),
        "comp_tier_start_affinity": round(float(cand.get("comp_tier_start_affinity", cand["recent_start_affinity"])), 3),
        "league_start_share": round(float(cand.get("league_start_share", 0.0)), 3),
        "readiness_score": round(float(cand["readiness_score"]), 1),
        "risk_tier": str(cand["risk_tier"]),
        "quadrant": str(cand["quadrant"]),
        "atl_eq": round(float(cand.get("atl_eq") or 0.0), 1),
        "age": int(cand.get("age") or 26),
        "rating_avg": round(float(cand["rating_avg"]), 2),
        "market_value_eur": int(cand["market_value_eur"]),
        "backups": backups or [],
    }


def _line_att_def_weights(role: str) -> Tuple[float, float]:
    if role in ("ST", "AM_W"):
        return 1.00, 0.20
    if role == "CM_DM":
        return 0.65, 0.65
    if role == "WB_FB":
        return 0.55, 0.70
    if role == "CB":
        return 0.15, 1.00
    if role == "GK":
        return 0.00, 0.85
    return 0.50, 0.50


def _player_impact_value(cand: Optional[Dict[str, Any]]) -> float:
    """Scalar value of a starter combining EB rating, log market value, Engine 1 on/off, and goal-involvement p90."""
    if not cand:
        return 0.0
    r_val = (float(cand.get("rating_avg", 6.65)) - 6.30) * 0.055
    mv = int(cand.get("market_value_eur") or 0)
    mv_val = clamp(math.log1p(mv / 1_000_000.0) * 0.008, 0.0, 0.032) if mv > 0 else 0.0
    oo_val = clamp(float(cand.get("on_off_npxg_diff_p90") or 0.0) * 0.03, -0.02, 0.03)
    ga_val = clamp(float(cand.get("npxg_xa_p90") or 0.0) * 0.015, 0.0, 0.018)
    return r_val + mv_val + oo_val + ga_val


def project_match_lineup_and_impact(
    conn,
    team_id: int,
    target_formation: str,
    environment_ctx: Optional[Dict[str, Any]] = None,
    engine2_ml: Optional[Dict[str, Any]] = None,
    engine1: Optional[Dict[str, Any]] = None,
    cutoff_utc: Optional[datetime] = None,
    target_kickoff_utc: Optional[datetime] = None,
    rest_players: Optional[Sequence[str]] = None,
    tactical_params: Optional[Dict[str, Any]] = None,
    tm_club_id: Optional[int] = None,
    domestic_league_id: int = 0,
) -> Tuple[Dict[str, Any], List[FactorContribution]]:
    """
    Engine 3.5 — Adaptive 2D Tactical Slot Lineup Projector, Competition-Tier Affinity &
    Orthogonal Injury/Rotation Counterfactual Model.
    Pure engine module (zero raw SQL, zero CJK UI prose, strictly causal when `cutoff_utc` is set).
    """
    tid = int(team_id)
    if conn is None or tid <= 0:
        return {"available": False, "reason": "no_connection"}, []

    is_causal_mode = cutoff_utc is not None
    store = StorageFacade(conn)
    recent_pm = store.players.get_recent_team_players(tid, limit_matches=10, before_utc=cutoff_utc)
    all_pm = (
        store.players.get_team_player_history_before(tid, cutoff_utc, only_played=False)
        if is_causal_mode
        else store.players.get_team_appearances(tid, only_played=False)
    )
    team_matches_df, unavail_hist_df = store.players.get_team_matches_and_unavailable_before(tid, before_utc=cutoff_utc)
    master_profiles = store.players.get_player_master_profiles(team_id=tid)
    avail_map = store.players.get_effective_availability(
        tid,
        before_utc=cutoff_utc,
        include_live_squad=(not is_causal_mode),
        ref_utc=target_kickoff_utc,
        tm_club_id=tm_club_id,
    )

    # Index Engine 2.5 ML readiness by player_id
    ml_by_pid: Dict[int, Dict[str, Any]] = {}
    for mp in ((engine2_ml or {}).get("players") or []):
        pid = int(mp.get("player_id") or 0)
        if pid > 0:
            ml_by_pid[pid] = mp

    # Index read-only V2.1 Engine 1 player baseline metrics via NFKD-normalized name join (non-causal preview only)
    e1_by_norm_name: Dict[str, Dict[str, Any]] = {}
    if isinstance(engine1, dict) and not is_causal_mode:
        for bucket in ("core_players_by_9dims", "small_sample_watch"):
            for p in (engine1.get(bucket) or []):
                if isinstance(p, dict) and p.get("player_name"):
                    e1_by_norm_name[_norm_player_name(p["player_name"])] = p
        for line_list in ((engine1.get("players") or {}).values()):
            if isinstance(line_list, list):
                for p in line_list:
                    if isinstance(p, dict) and p.get("player_name"):
                        e1_by_norm_name.setdefault(_norm_player_name(p["player_name"]), p)

    # Learn empirical 11 2D slots from recent starters
    starters_hist = recent_pm[recent_pm["is_starter"].astype(bool)].copy() if not recent_pm.empty else pd.DataFrame()
    slots, slot_source = _learn_empirical_2d_slots(starters_hist, target_formation)

    # Resolve environment context & competition tier stratification (3 clean tiers)
    our_env = (environment_ctx or {}).get("our_environment") or (environment_ctx or {}).get("our") or {}
    rot_prop = float(our_env.get("rotation_propensity") or 0.0)
    raw_target_tier = str(our_env.get("competition_tier") or "DOMESTIC_LEAGUE")
    target_tier = _collapse_comp_tier(raw_target_tier)
    hist_rot = our_env.get("historical_cup_rotation") or {}
    cup_rot_delta = float(hist_rot.get("cup_rotation_delta") or 0.0) if hist_rot.get("available") else 0.0
    dom_lg_id = int(domestic_league_id or (our_env.get("domestic_stakes_detail") or {}).get("competition_id") or 0)

    # Classify all historical team matches (< cutoff_utc) into 3 clean tiers + build unavailability lookup
    match_tier_map: Dict[int, str] = {}
    match_ko_map: Dict[int, datetime] = {}
    tier_matches_by_tier: Dict[str, List[Tuple[int, datetime]]] = {
        "DOMESTIC_LEAGUE": [],
        "UEFA_CHAMPIONS_LEAGUE": [],
        "SECONDARY_OR_DOMESTIC_CUP": [],
    }
    if team_matches_df is not None and not team_matches_df.empty:
        for _, mr in team_matches_df.iterrows():
            mid_m = int(mr["match_id"])
            ko_m = pd.to_datetime(mr["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            cid_m = int(mr.get("competition_id") or 0)
            cname_m = str(mr.get("competition") or "")
            raw_t = classify_competition_tier(cid_m, cname_m, domestic_league_id=dom_lg_id)
            c_tier = _collapse_comp_tier(raw_t)
            match_tier_map[mid_m] = c_tier
            match_ko_map[mid_m] = ko_m
            tier_matches_by_tier[c_tier].append((mid_m, ko_m))

    unavail_mids_by_pid: Dict[int, set[int]] = {}
    if unavail_hist_df is not None and not unavail_hist_df.empty:
        for _, ur in unavail_hist_df.iterrows():
            up = int(ur.get("player_id") or 0)
            um = int(ur.get("match_id") or 0)
            if up > 0 and um > 0:
                unavail_mids_by_pid.setdefault(up, set()).add(um)

    n_tier_team_matches = len(tier_matches_by_tier.get(target_tier, []))
    first_team_ko = min(match_ko_map.values()) if match_ko_map else None

    # Build recency-ordered match_id rank (0 = most recent match) + reference kickoff for workload derivation
    recent_mids_desc: List[int] = []
    ref_ko_for_load: Optional[datetime] = target_kickoff_utc.replace(tzinfo=None) if isinstance(target_kickoff_utc, datetime) else None
    if not recent_pm.empty and "kickoff_utc" in recent_pm.columns:
        m_order = (
            recent_pm[["match_id", "kickoff_utc"]]
            .drop_duplicates("match_id")
            .sort_values("kickoff_utc", ascending=False)
        )
        recent_mids_desc = [int(m) for m in m_order["match_id"].tolist()]
        if ref_ko_for_load is None and not m_order.empty:
            ref_ko_for_load = pd.to_datetime(m_order.iloc[0]["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
    mid_rank = {mid: idx for idx, mid in enumerate(recent_mids_desc)}
    decay_base = float((tactical_params or {}).get("lineup_recency_decay", 0.78))
    max_recency_denom = sum(decay_base ** k for k in range(min(len(recent_mids_desc), 8))) or 1.0

    rest_tokens = [str(r).strip().lower() for r in (rest_players or []) if str(r).strip()]

    # Assemble unified squad candidate pool
    candidate_pids: set[int] = set()
    if not all_pm.empty:
        candidate_pids.update(int(x) for x in all_pm["player_id"].dropna().unique() if int(x) > 0)
    if not is_causal_mode:
        candidate_pids.update(int(pid) for pid in master_profiles.keys() if int(pid) > 0)

    all_candidates: List[Dict[str, Any]] = []
    available_candidates: List[Dict[str, Any]] = []
    unavailable_ledger: List[Dict[str, Any]] = []

    for pid in sorted(candidate_pids):
        p_all = all_pm[all_pm["player_id"].astype(int) == pid] if not all_pm.empty else pd.DataFrame()
        p_played = p_all[p_all["minutes_played"] > 0] if not p_all.empty else pd.DataFrame()
        p_starts = p_all[p_all["is_starter"].astype(bool)] if not p_all.empty else pd.DataFrame()
        prof = master_profiles.get(pid) or {}
        ml_p = ml_by_pid.get(pid) or {}

        pname = str(
            (p_all.iloc[-1]["player_name"] if not p_all.empty else "")
            or prof.get("player_name")
            or ml_p.get("player_name")
            or f"player_{pid}"
        )
        e1_p = e1_by_norm_name.get(_norm_player_name(pname)) or {}

        pos_desc = str(prof.get("position_ids_desc") or "")
        pos_tokens = _parse_pos_tokens(pos_desc)
        master_roles = _infer_roles_from_pos_desc(pos_desc, fallback_role="")

        pos_line = str(
            (p_starts.groupby("position_line")["minutes_played"].sum().idxmax() if not p_starts.empty else "")
            or (p_played.groupby("position_line")["minutes_played"].sum().idxmax() if not p_played.empty else "")
            or prof.get("latest_position_line")
            or ml_p.get("position_line")
            or "MID"
        )
        modal_start_role = ""
        if not p_starts.empty and "tactical_role" in p_starts.columns:
            valid_sr = p_starts[p_starts["tactical_role"].astype(str).str.strip() != ""]
            if not valid_sr.empty:
                modal_start_role = str(valid_sr.groupby("tactical_role")["minutes_played"].sum().idxmax())
        modal_play_role = ""
        if not p_played.empty and "tactical_role" in p_played.columns:
            valid_pr = p_played[p_played["tactical_role"].astype(str).str.strip() != ""]
            if not valid_pr.empty:
                modal_play_role = str(valid_pr.groupby("tactical_role")["minutes_played"].sum().idxmax())

        tact_role = str(
            modal_start_role
            or (master_roles[0] if master_roles else "")
            or modal_play_role
            or prof.get("latest_tactical_role")
            or ml_p.get("tactical_role")
            or {"GK": "GK", "DEF": "CB", "MID": "CM_DM", "FWD": "ST"}.get(pos_line, "CM_DM")
        )
        eligible_roles = _infer_roles_from_pos_desc(pos_desc, fallback_role=tact_role)

        # Average starting 2D coordinates
        pos_x_valid = p_starts[p_starts["pos_x"].astype(float) > 0.01] if not p_starts.empty else pd.DataFrame()
        avg_x = float(pos_x_valid["pos_x"].mean()) if not pos_x_valid.empty else 0.0
        avg_y = float(pos_x_valid["pos_y"].mean()) if not pos_x_valid.empty else 0.5

        # Exponentially decayed recent start affinity across last 8 team matches
        rec_start_num = 0.0
        rec_app_5 = 0
        if not recent_pm.empty:
            pr = recent_pm[recent_pm["player_id"].astype(int) == pid]
            for _, rr in pr.iterrows():
                rk = mid_rank.get(int(rr["match_id"]), 99)
                mins_rr = int(rr["minutes_played"])
                if rk < 8:
                    w = decay_base ** rk
                    if bool(rr["is_starter"]):
                        rec_start_num += w
                    elif mins_rr >= 20:
                        rec_start_num += 0.25 * w
                if rk < 5 and mins_rr > 0:
                    rec_app_5 += 1
        rec_affinity = clamp(rec_start_num / max_recency_denom, 0.0, 1.0)

        # Unbiased 3-tier competition start affinity & domestic league start share
        started_mids = set(int(m) for m in p_starts["match_id"].dropna().unique().tolist()) if not p_starts.empty else set()
        seen_mids = set(int(m) for m in p_all["match_id"].dropna().unique().tolist()) if not p_all.empty else set()
        p_unavail_mids = unavail_mids_by_pid.get(pid, set())
        seen_kos = [match_ko_map[m] for m in (seen_mids | p_unavail_mids) if m in match_ko_map]
        first_seen_ko = min(seen_kos) if seen_kos else first_team_ko

        def _tier_stats(tier_key: str) -> Tuple[int, int]:
            elig = 0
            st_cnt = 0
            for mid_m, ko_m in tier_matches_by_tier.get(tier_key, []):
                if first_seen_ko is not None and ko_m < first_seen_ko:
                    continue
                if mid_m in p_unavail_mids:
                    continue
                elig += 1
                if mid_m in started_mids:
                    st_cnt += 1
            return st_cnt, elig

        s_tier, n_tier = _tier_stats(target_tier)
        s_league, n_league = _tier_stats("DOMESTIC_LEAGUE")
        k_c = 2.0
        comp_tier_aff = (s_tier + k_c * rec_affinity) / (n_tier + k_c) if n_tier >= 1 else rec_affinity
        league_tier_aff = (s_league + k_c * rec_affinity) / (n_league + k_c) if n_league >= 1 else rec_affinity
        target_tier_start_rate = (s_tier / n_tier) if n_tier >= 1 else rec_affinity
        league_start_share = (s_league / n_league) if n_league >= 2 else rec_affinity

        # Continuous causal Banister ATL & 28d/14d workload fallback from all_pm (opponent & backtest symmetry!)
        eff_age = int(ml_p.get("age") or prof.get("latest_age") or (int(p_all.iloc[-1]["age"]) if (not p_all.empty and "age" in p_all.columns and int(p_all.iloc[-1]["age"] or 0) > 0) else 26))
        tau_a = age_recovery_tau_days(eff_age)
        w_met = ROLE_METABOLIC_WEIGHT.get(tact_role, 1.0)
        derived_mins_14d = 0.0
        derived_eq_28d = 0.0
        derived_atl = 0.0
        season_mins = float(p_played["minutes_played"].astype(float).sum()) if not p_played.empty else 0.0
        if ref_ko_for_load is not None and not p_played.empty:
            for _, rr in p_played.iterrows():
                mid_rr = int(rr["match_id"])
                ko_rr = match_ko_map.get(mid_rr)
                if ko_rr is None and pd.notna(rr.get("kickoff_utc")):
                    ko_rr = pd.to_datetime(rr["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
                if ko_rr is None:
                    continue
                dd = (ref_ko_for_load - ko_rr).total_seconds() / 86400.0
                if dd <= 0.0:
                    continue
                m_rr = float(rr["minutes_played"] or 0.0)
                eq_l = m_rr * w_met
                if dd <= 60.0:
                    derived_atl += eq_l * math.exp(-dd / tau_a)
                if dd <= 28.0:
                    derived_eq_28d += eq_l
                if dd <= 14.0:
                    derived_mins_14d += m_rr

        # Quality prior (EB-shrunk rating + restored Engine 1 on/off + market value)
        n_m = int(len(p_played))
        ratings = p_played["rating"].astype(float) if not p_played.empty else pd.Series(dtype=float)
        valid_r = ratings[ratings > 0.1]
        raw_rating = float(valid_r.mean()) if not valid_r.empty else 6.65
        eb_rating = (raw_rating * len(valid_r) + 6.70 * 4.0) / (len(valid_r) + 4.0)
        mv = int(prof.get("market_value_eur") or 0)
        mv_bonus = clamp(math.log1p(mv / 1_000_000.0) * 1.4, 0.0, 5.5) if mv > 0 else 0.0
        on_off = float(e1_p.get("on_off_npxg_diff_p90") or 0.0)
        if is_causal_mode:
            if not p_played.empty and season_mins > 0.0:
                sum_xg = float(p_played["xg"].astype(float).sum()) if "xg" in p_played.columns else 0.0
                sum_xa = float(p_played["xa"].astype(float).sum()) if "xa" in p_played.columns else 0.0
                npxg_xa_p90 = ((sum_xg + sum_xa) / max(season_mins / 90.0, 1.0)) * (season_mins / (season_mins + 270.0))
            else:
                npxg_xa_p90 = 0.0
        else:
            npxg_xa_p90 = float(
                e1_p.get("npxg_xa_p90")
                if e1_p.get("npxg_xa_p90") is not None
                else (float(e1_p.get("gs_weighted_xg_p90") or 0.0) + float(e1_p.get("gs_weighted_xa_p90") or 0.0))
            )
        quality_score = clamp((eb_rating - 6.30) * 10.0 + clamp(on_off * 2.5, -2.5, 3.5) + mv_bonus, 0.0, 16.0)

        # Multi-source hard availability exclusion
        av_info = avail_map.get(pid)
        is_custom_rested = any(tok in pname.lower() for tok in rest_tokens)
        is_ml_out = (
            (not is_causal_mode)
            and bool(ml_p and (not ml_p.get("is_available_for_selection", True) or ml_p.get("risk_tier") == "UNAVAILABLE_OUT"))
        )
        is_hard_out = bool((av_info and av_info.get("is_hard_excluded")) or is_ml_out or is_custom_rested)

        avail_status = (
            "CUSTOM_RESTED" if is_custom_rested
            else (str(av_info["status"]) if av_info else (str(ml_p.get("availability_status")) if is_ml_out else "AVAILABLE"))
        )
        exp_return = str((av_info or {}).get("expected_return") or (ml_p.get("expected_return") if not is_causal_mode else "") or "")
        reason_detail = str(
            "manual_rest_override" if is_custom_rested
            else ((av_info or {}).get("reason_detail") or (ml_p.get("unavailable_reason") if not is_causal_mode else "") or "")
        )
        sources = list(
            (av_info or {}).get("sources")
            or (ml_p.get("availability_sources") if not is_causal_mode else None)
            or ([] if not is_custom_rested else ["user_rest_override"])
        )

        use_ml_ready = bool(ml_p and not is_hard_out and not is_causal_mode)
        eff_mins_14d = float(ml_p.get("raw_mins_14d") or 0.0) if use_ml_ready else derived_mins_14d
        eff_eq_28d = float(ml_p.get("eq_mins_28d") or 0.0) if use_ml_ready else derived_eq_28d
        eff_atl_eq = float(ml_p.get("atl_eq") or 0.0) if use_ml_ready else derived_atl

        cand_obj = {
            "player_id": pid,
            "player_name": pname,
            "position_line": pos_line,
            "tactical_role": tact_role,
            "position_ids_desc": pos_desc,
            "pos_tokens": pos_tokens,
            "eligible_roles": eligible_roles,
            "avg_pos_x": round(avg_x, 3),
            "avg_pos_y": round(avg_y, 3),
            "sample_matches": n_m,
            "season_mins": round(season_mins, 1),
            "recent_start_affinity": round(rec_affinity, 3),
            "comp_tier_start_affinity": round(comp_tier_aff, 3),
            "league_tier_affinity": round(league_tier_aff, 3),
            "target_tier_starts": int(s_tier),
            "target_tier_eligible": int(n_tier),
            "target_tier_start_rate": round(target_tier_start_rate, 3),
            "league_start_share": round(league_start_share, 3),
            "recent_app_count_5": rec_app_5,
            "rating_avg": round(eb_rating, 2),
            "on_off_npxg_diff_p90": round(on_off, 3),
            "npxg_xa_p90": round(npxg_xa_p90, 3),
            "market_value_eur": mv,
            "quality_score": round(quality_score, 2),
            "age": eff_age,
            "readiness_score": float(ml_p.get("readiness_score") if use_ml_ready else 74.0),
            "risk_tier": str(ml_p.get("risk_tier") if use_ml_ready else "GREEN_READY"),
            "quadrant": str(ml_p.get("quadrant") if use_ml_ready else "Q1_FRESH_STRONG"),
            "raw_mins_14d": round(eff_mins_14d, 1),
            "eq_mins_28d": round(eff_eq_28d, 1),
            "atl_eq": round(eff_atl_eq, 1),
            "availability_status": avail_status,
            "is_hard_excluded": is_hard_out,
            "expected_return": exp_return,
            "reason_detail": reason_detail,
            "sources": sources,
        }
        if n_m > 0 or not p_all.empty or mv >= 500_000 or is_hard_out:
            all_candidates.append(cand_obj)
            if is_hard_out:
                unavailable_ledger.append(
                    {
                        "player_id": pid,
                        "player_name": pname,
                        "position_line": pos_line,
                        "tactical_role": tact_role,
                        "status": avail_status,
                        "expected_return": exp_return,
                        "reason_detail": reason_detail,
                        "sources": sources,
                        "recent_start_affinity": round(rec_affinity, 3),
                        "rating_avg": round(eb_rating, 2),
                        "market_value_eur": mv,
                    }
                )
            else:
                available_candidates.append(cand_obj)

    # Detect empirical cup GK rotation (only allow GK cup switch when confirmed >=2 cup starts & >=50% rate)
    avail_gks = [c for c in available_candidates if c["tactical_role"] == "GK" or c["position_line"] == "GK"]
    has_cup_gk_rotation = bool(
        target_tier == "SECONDARY_OR_DOMESTIC_CUP"
        and len(avail_gks) >= 2
        and any(
            int(g["target_tier_starts"]) >= 2
            and float(g["target_tier_start_rate"]) >= 0.50
            and float(g["league_start_share"]) <= 0.35
            for g in avail_gks
        )
    )

    # =========================================================================
    # 3 STRICTLY ORTHOGONAL COUNTERFACTUAL XIs
    #   (1) ideal_full_strength_xi     : all_candidates,       domestic-league anchored when cup, apply_rotation_discount=False
    #   (2) available_full_strength_xi : available_candidates, domestic-league anchored when cup, apply_rotation_discount=False
    #   (3) projected_xi               : available_candidates, use_comp_tier=True,               apply_rotation_discount=True
    # =========================================================================
    n_league_team_matches = len(tier_matches_by_tier.get("DOMESTIC_LEAGUE", []))
    anchor_baseline_to_league = bool(
        (target_tier == "SECONDARY_OR_DOMESTIC_CUP" or (target_tier == "DOMESTIC_LEAGUE" and rot_prop < 0.25))
        and n_league_team_matches >= 3
    )
    ideal_full_strength_xi, _ = _solve_hungarian_xi(
        slots=slots,
        candidates=all_candidates,
        rotation_propensity=0.0,
        apply_rotation_discount=False,
        use_comp_tier=anchor_baseline_to_league,
        target_tier="DOMESTIC_LEAGUE" if anchor_baseline_to_league else target_tier,
        n_tier_team_matches=n_league_team_matches if anchor_baseline_to_league else 0,
    )
    available_full_strength_xi, _ = _solve_hungarian_xi(
        slots=slots,
        candidates=available_candidates,
        rotation_propensity=0.0,
        apply_rotation_discount=False,
        use_comp_tier=anchor_baseline_to_league,
        target_tier="DOMESTIC_LEAGUE" if anchor_baseline_to_league else target_tier,
        n_tier_team_matches=n_league_team_matches if anchor_baseline_to_league else 0,
    )

    # Formal per-slot senior bench-depth guard evaluated cleanly against available_full_strength_xi
    avail_nr_pids = {int(r["player_id"]) for r in available_full_strength_xi}
    slot_by_code = {str(s["slot_code"]): s for s in slots}
    slot_has_backup: Dict[str, bool] = {}
    for r in available_full_strength_xi:
        sc = str(r["slot_code"])
        sl_obj = slot_by_code.get(sc)
        if sl_obj is None or sl_obj["expected_role"] == "GK":
            slot_has_backup[sc] = False
            continue
        slot_has_backup[sc] = any(
            _is_qualified_senior_backup(sl_obj, b, int(r["player_id"]), avail_nr_pids)
            for b in available_candidates
        )
    qualified_rotation_depth_available = sum(1 for k, v in slot_has_backup.items() if v) >= 2

    projected_xi, projected_bench = _solve_hungarian_xi(
        slots=slots,
        candidates=available_candidates,
        rotation_propensity=rot_prop,
        apply_rotation_discount=True,
        use_comp_tier=True,
        target_tier=target_tier,
        cup_rot_delta=cup_rot_delta,
        n_tier_team_matches=n_tier_team_matches,
        has_cup_gk_rotation=has_cup_gk_rotation,
        slot_has_backup=slot_has_backup,
    )

    cand_all_map = {int(c["player_id"]): c for c in all_candidates}
    cand_avail_map = {int(c["player_id"]): c for c in available_candidates}
    proj_by_slot = {r["slot_code"]: r for r in projected_xi}
    avail_nr_by_slot = {r["slot_code"]: r for r in available_full_strength_xi}

    def _xi_att_def_val(xi_rows: List[Dict[str, Any]], cmap: Dict[int, Dict[str, Any]]) -> Tuple[float, float]:
        av, dv = 0.0, 0.0
        for r in xi_rows:
            wa, wd = _line_att_def_weights(str(r["expected_role"]))
            v = _player_impact_value(cmap.get(int(r["player_id"])))
            av += wa * v
            dv += wd * v
        return av, dv

    ideal_att_val, ideal_def_val = _xi_att_def_val(ideal_full_strength_xi, cand_all_map)
    avail_att_val, avail_def_val = _xi_att_def_val(available_full_strength_xi, cand_avail_map)
    proj_att_val, proj_def_val = _xi_att_def_val(projected_xi, cand_avail_map)

    # Cascade-shift-safe missing-starter attribution: match missing ideal starters to NET XI entrants ((2) \ (1))
    ideal_pids = {int(r["player_id"]) for r in ideal_full_strength_xi}
    net_entrants = [r for r in available_full_strength_xi if int(r["player_id"]) not in ideal_pids]
    used_entrant_pids: set[int] = set()

    missing_starters: List[Dict[str, Any]] = []
    for fs_row in ideal_full_strength_xi:
        f_pid = int(fs_row["player_id"])
        cand_full = cand_all_map.get(f_pid)
        if not cand_full or not cand_full["is_hard_excluded"]:
            continue
        sl_obj = slot_by_code.get(str(fs_row["slot_code"]))
        best_ent = None
        best_ent_score = -1e9
        for ent in net_entrants:
            epid = int(ent["player_id"])
            if epid in used_entrant_pids:
                continue
            ecand = cand_avail_map.get(epid)
            if not ecand:
                continue
            c_fit = _compute_role_compat(sl_obj, ecand) if sl_obj else 0.0
            if ent["slot_code"] == fs_row["slot_code"]:
                c_fit += 1.0
            if c_fit > best_ent_score:
                best_ent_score = c_fit
                best_ent = ent
        if best_ent is not None:
            used_entrant_pids.add(int(best_ent["player_id"]))
            rep_row = best_ent
        else:
            rep_row = avail_nr_by_slot.get(fs_row["slot_code"]) or proj_by_slot.get(fs_row["slot_code"])
        rep_cand = cand_avail_map.get(int(rep_row["player_id"])) if rep_row else None
        rating_gap = max(0.0, float(cand_full["rating_avg"]) - float(rep_cand["rating_avg"] if rep_cand else 6.65))
        indiv_drop = clamp(_player_impact_value(cand_full) - _player_impact_value(rep_cand), 0.005, 0.045)
        missing_starters.append(
            {
                "slot_code": fs_row["slot_code"],
                "expected_role": fs_row["expected_role"],
                "missing_player_id": f_pid,
                "missing_player_name": fs_row["player_name"],
                "status": cand_full["availability_status"],
                "expected_return": cand_full["expected_return"],
                "replacement_player_id": rep_row["player_id"] if rep_row else None,
                "replacement_player_name": rep_row["player_name"] if rep_row else "UNASSIGNED",
                "rating_gap": round(rating_gap, 2),
                "estimated_impact_pct": round(-indiv_drop * 100.0, 2),
            }
        )

    att_drop_raw = max(0.0, ideal_att_val - avail_att_val) if missing_starters else 0.0
    def_drop_raw = max(0.0, ideal_def_val - avail_def_val) if missing_starters else 0.0
    if missing_starters and att_drop_raw < 0.005 * len(missing_starters):
        att_drop_raw = max(att_drop_raw, 0.005 * sum(_line_att_def_weights(m["expected_role"])[0] for m in missing_starters))
    if missing_starters and def_drop_raw < 0.005 * len(missing_starters):
        def_drop_raw = max(def_drop_raw, 0.005 * sum(_line_att_def_weights(m["expected_role"])[1] for m in missing_starters))

    tp = tactical_params or {}
    pers_scale = float(tp.get("personnel_impact_scale", 1.0))
    att_mod_delta = round(clamp(-att_drop_raw * pers_scale, -0.10, 0.0), 4)
    def_mod_delta = round(clamp(def_drop_raw * pers_scale, 0.0, 0.10), 4)

    # Orthogonal Rotation Lineup Impact ((3) vs (2)) — NO artificial 0.005 floor!
    proj_pids = {int(r["player_id"]) for r in projected_xi}
    rot_entrants = [r for r in projected_xi if int(r["player_id"]) not in avail_nr_pids]
    used_rot_ent: set[int] = set()
    next_fx = our_env.get("next_fixture_7d") or {}
    hours_to_next = next_fx.get("hours_after_target")
    sandwich_code = str(our_env.get("sandwich_code") or "NO_IMMEDIATE_CONGESTION")

    rotated_out_healthy: List[Dict[str, Any]] = []
    for r in available_full_strength_xi:
        r_pid = int(r["player_id"])
        if r_pid in proj_pids:
            continue
        rcand = cand_avail_map.get(r_pid) or {}
        sl_obj = slot_by_code.get(str(r["slot_code"]))
        rep_r = None
        best_s = -1e9
        for ent in rot_entrants:
            epid = int(ent["player_id"])
            if epid in used_rot_ent:
                continue
            ecand = cand_avail_map.get(epid)
            if not ecand:
                continue
            cf = _compute_role_compat(sl_obj, ecand) if sl_obj else 0.0
            if ent["slot_code"] == r["slot_code"]:
                cf += 1.0
            if cf > best_s:
                best_s = cf
                rep_r = ent
        if rep_r is not None:
            used_rot_ent.add(int(rep_r["player_id"]))
        else:
            rep_r = proj_by_slot.get(r["slot_code"])

        rcodes: List[str] = []
        if sandwich_code != "NO_IMMEDIATE_CONGESTION":
            rcodes.append(sandwich_code)
        if target_tier == "SECONDARY_OR_DOMESTIC_CUP" and float(rcand.get("target_tier_start_rate", 1.0)) <= 0.35 and int(rcand.get("target_tier_eligible", 0)) >= 2:
            rcodes.append("COACH_CUP_ROTATION_TIER_AFFINITY")
        if float(rcand.get("atl_eq", 0.0)) >= 90.0 or float(rcand.get("raw_mins_14d", 0.0)) >= 225.0 or rcand.get("quadrant") == "Q2_OVERLOAD_RISK":
            rcodes.append("HIGH_RECENT_LOAD")
        if int(rcand.get("age", 26)) >= 31:
            rcodes.append("VETERAN_RECOVERY_PROTECTION")
        if not rcodes:
            rcodes.append("STRATEGIC_SQUAD_ROTATION")

        rotated_out_healthy.append(
            {
                "slot_code": r["slot_code"],
                "expected_role": r["expected_role"],
                "player_id": r_pid,
                "player_name": r["player_name"],
                "replacement_player_id": int(rep_r["player_id"]) if rep_r else None,
                "replacement_name": str(rep_r["player_name"]) if rep_r else "",
                "reason_codes": rcodes,
                "league_start_share": round(float(rcand.get("league_start_share", 0.0)), 3),
                "cup_start_rate": round(float(rcand.get("target_tier_start_rate", 0.0)), 3),
                "atl_eq": round(float(rcand.get("atl_eq", 0.0)), 1),
                "raw_mins_14d": round(float(rcand.get("raw_mins_14d", 0.0)), 1),
                "hours_to_next": hours_to_next,
            }
        )

    rot_att_raw = (avail_att_val - proj_att_val) if rotated_out_healthy else 0.0
    rot_def_raw = (avail_def_val - proj_def_val) if rotated_out_healthy else 0.0
    rot_att_delta = round(clamp(-rot_att_raw * pers_scale, -0.09, 0.03), 4)
    rot_def_delta = round(clamp(rot_def_raw * pers_scale, -0.03, 0.09), 4)

    factors: List[FactorContribution] = []
    if abs(att_mod_delta) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="PERSONNEL_INJURY_ATT_DROP",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_for",
                value=round(1.0 + att_mod_delta, 4),
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if len(missing_starters) >= 2 else ConfidenceTier.MEDIUM,
                sample_n=len(missing_starters),
                higher_is_better=True,
                evidence={
                    "missing_starters": [m["missing_player_name"] for m in missing_starters],
                    "delta": att_mod_delta,
                },
            )
        )
    if abs(def_mod_delta) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="PERSONNEL_INJURY_DEF_DROP",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_against",
                value=round(1.0 + def_mod_delta, 4),
                mode="multiplier",
                confidence=ConfidenceTier.HIGH if len(missing_starters) >= 2 else ConfidenceTier.MEDIUM,
                sample_n=len(missing_starters),
                higher_is_better=False,
                evidence={
                    "missing_starters": [m["missing_player_name"] for m in missing_starters],
                    "delta": def_mod_delta,
                },
            )
        )
    if abs(rot_att_delta) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="LINEUP_ROTATION_ATT_SHIFT",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_for",
                value=round(1.0 + rot_att_delta, 4),
                mode="multiplier",
                confidence=ConfidenceTier.MEDIUM,
                sample_n=len(rotated_out_healthy),
                higher_is_better=True,
                evidence={
                    "rotated_starters": [x["player_name"] for x in rotated_out_healthy],
                    "delta": rot_att_delta,
                },
            )
        )
    if abs(rot_def_delta) >= 0.005:
        factors.append(
            FactorContribution(
                engine_id="engine3_tactical",
                factor_code="LINEUP_ROTATION_DEF_SHIFT",
                domain=FactorDomain.TACTICAL,
                target_metric="expected_npxg_against",
                value=round(1.0 + rot_def_delta, 4),
                mode="multiplier",
                confidence=ConfidenceTier.MEDIUM,
                sample_n=len(rotated_out_healthy),
                higher_is_better=False,
                evidence={
                    "rotated_starters": [x["player_name"] for x in rotated_out_healthy],
                    "delta": rot_def_delta,
                },
            )
        )

    # =========================================================================
    # V6.0 PASS-1 O(1) CLOSED-FORM VORP RE-WEIGHTING OVER PASS-0 `rl_q_base`
    # Strictly preserves Pass 0 -> Pass 1 DAG (zero backward cycle into Engine 2.5!)
    # =========================================================================
    _ctx_start_share = compute_injury_excluded_start_share(
        all_pm,
        unavail_hist_df,
        tid,
        competition_id=dom_lg_id if dom_lg_id > 0 else None,
        before_utc=cutoff_utc,
    )
    rl_gov_players: List[Dict[str, Any]] = []
    a2_candidates: List[Dict[str, Any]] = []
    r_rep_neutral = 0.85

    def _flank_side_fit(sl_code: str, b_cand: Dict[str, Any]) -> float:
        """Left/right flank and exact position token alignment for natural bench backup matching."""
        sc_u = str(sl_code or "").upper()
        toks = [str(t).upper() for t in (b_cand.get("pos_tokens") or [])]
        by = float(b_cand.get("avg_pos_y") or 0.5)
        bx = float(b_cand.get("avg_pos_x") or 0.0)
        adj = 0.0
        if sc_u in ("LWB", "LB", "LW", "LM"):
            if any(t in toks for t in ("LB", "LWB", "LM")):
                adj += 0.18
            elif any(t in toks for t in ("RB", "RWB", "RM", "RW")) and not any(t in toks for t in ("LB", "LWB", "LM", "LW")):
                adj -= 0.16
            if bx > 0.05:
                adj += 0.06 if by <= 0.45 else (-0.08 if by >= 0.58 else 0.0)
        elif sc_u in ("RWB", "RB", "RW", "RM"):
            if any(t in toks for t in ("RB", "RWB", "RM")):
                adj += 0.18
            elif any(t in toks for t in ("LB", "LWB", "LM", "LW")) and not any(t in toks for t in ("RB", "RWB", "RM", "RW")):
                adj -= 0.16
            if bx > 0.05:
                adj += 0.06 if by >= 0.55 else (-0.08 if by <= 0.42 else 0.0)
        elif sc_u in ("LCB", "CCB", "RCB", "CB") and "CB" in toks:
            adj += 0.12
        elif sc_u in ("ST", "LST", "RST", "CF") and any(t in toks for t in ("ST", "CF")):
            adj += 0.12
        return adj

    for slot_row in projected_xi:
        spid = int(slot_row["player_id"])
        sc = str(slot_row["slot_code"])
        sl_obj = slot_by_code.get(sc)
        cand_s = cand_avail_map.get(spid) or {}
        ml_s = ml_by_pid.get(spid) or {}
        is_gk = (str(slot_row.get("expected_role") or "") == "GK") or (str(slot_row.get("tactical_role") or "") == "GK")

        if is_gk:
            gk_code = str(ml_s.get("gk_governance_code") or "GK_AVAILABLE_90M")
            if gk_code not in ("GK_AVAILABLE_90M", "GK_MEDICAL_GATE10_CHECK"):
                gk_code = "GK_AVAILABLE_90M"
            slot_row["rl_recommended_action"] = gk_code
            slot_row["rl_protection_gain"] = 0.0
            slot_row["qualified_backup_available"] = True
            slot_row["replacement_player_name"] = ""
            slot_row["estimated_replacement_drop_pct"] = 0.0
            slot_row["depth_warning_code"] = ""
            rl_gov_players.append(
                {
                    "player_id": spid,
                    "player_name": str(slot_row["player_name"]),
                    "slot_code": sc,
                    "tactical_role": "GK",
                    "rl_recommended_action": gk_code,
                    "rl_protection_gain": 0.0,
                    "qualified_backup_available": True,
                    "replacement_player_name": "",
                    "estimated_replacement_drop_pct": 0.0,
                    "depth_warning_code": "",
                    "ifab_protection_rank": None,
                    "counterfactual_freshness_next": {},
                }
            )
            continue

        # Identify best qualified flank-compatible senior bench backup for this starter's slot
        qual_backups: List[Tuple[float, float, Dict[str, Any]]] = []
        any_backups: List[Tuple[float, float, Dict[str, Any]]] = []
        for b_cand in projected_bench:
            if sl_obj is None:
                continue
            rc = _compute_role_compat(sl_obj, b_cand)
            if rc < 0.25:
                continue
            flank_adj = _flank_side_fit(sc, b_cand)
            eff_rc = clamp(rc + 0.50 * flank_adj, 0.10, 1.15)
            b_val = _player_impact_value(b_cand)
            rank_sc = eff_rc * 0.22 + b_val + 0.10 * flank_adj
            any_backups.append((rank_sc, clamp(eff_rc, 0.15, 1.0), b_cand))
            if _is_qualified_senior_backup(sl_obj, b_cand, spid, proj_pids):
                qual_backups.append((rank_sc, clamp(eff_rc, 0.15, 1.0), b_cand))
        qual_backups.sort(key=lambda x: -x[0])
        any_backups.sort(key=lambda x: -x[0])

        qual_avail = len(qual_backups) > 0
        best_tuple = qual_backups[0] if qual_backups else (any_backups[0] if any_backups else None)
        best_bk = best_tuple[2] if best_tuple else None
        best_bk_rc = float(best_tuple[1]) if best_tuple else 0.0
        bk_name = str(best_bk["player_name"]) if best_bk else ""
        v_star = _player_impact_value(cand_s)
        if best_bk is not None:
            v_rep_raw = _player_impact_value(best_bk)
            v_rep = v_rep_raw * (0.78 + 0.22 * clamp(best_bk_rc, 0.25, 1.0)) - (0.015 if best_bk_rc < 0.70 else 0.0)
        else:
            v_rep = max(v_star - 0.045, 0.0)
        vorp_i = clamp(v_star - v_rep, 0.0, 0.08)
        drop_pct = round(-vorp_i * 100.0, 1)
        if abs(drop_pct) < 0.05:
            drop_pct = 0.0
        severe_drop = (not qual_avail) or (abs(drop_pct) >= 3.5)
        depth_warn = "SEVERE_DEPTH_DROP_WARNING" if severe_drop else ""

        q_base = dict(ml_s.get("rl_q_base") or {})
        if not q_base or not all(a in q_base for a in RL_ACTIONS):
            # Clean deterministic fallback when ml_s unavailable (e.g., opponent projection)
            atl_s = float(cand_s.get("atl_eq") or 0.0)
            pen = clamp((atl_s - 95.0) / 150.0, 0.0, 0.45)
            q_base = {
                "A0_REST": round(-0.02 + 0.15 * pen, 5),
                "A1_BENCH_SUB": round(0.03 + 0.10 * pen, 5),
                "A2_STARTER_TACTICAL_CAP": round(0.09 + 0.05 * pen, 5),
                "A3_STARTER_FULL": round(0.11 - 0.25 * pen, 5),
            }

        # O(1) closed-form VORP re-weighting (higher drop -> lower r_rep_i -> stronger incentive to keep starter on pitch)
        r_rep_i = clamp(0.88 - vorp_i * 3.0, 0.65, 0.88)
        q_eff: Dict[str, float] = {}
        for act in RL_ACTIONS:
            m_frac = ACTION_NOMINAL_MINS[act] / 90.0
            adj = m_frac * (r_rep_neutral - r_rep_i)
            # Extra thin-depth guardrail against full A0_REST when no qualified senior backup exists
            if (not qual_avail) and act == "A0_REST":
                adj -= 0.08
            q_eff[act] = round(float(q_base[act]) + adj, 5)

        rec_act = max(RL_ACTIONS, key=lambda a: q_eff[a])
        best_prot = max(q_eff["A0_REST"], q_eff["A1_BENCH_SUB"], q_eff["A2_STARTER_TACTICAL_CAP"])
        prot_gain = round(float(best_prot - q_eff["A3_STARTER_FULL"]), 4)

        # Preserve Pass-0 conservative physiological governance coherence on projected starters
        s_quad = str(ml_s.get("quadrant") or slot_row.get("quadrant") or "Q1_FRESH_STRONG")
        s_fresh = float(ml_s.get("physiological_freshness") or 75.0)
        s_exp_phys = float(ml_s.get("expected_physical_score") or slot_row.get("readiness_score") or 70.0)
        s_base_act = str(ml_s.get("rl_recommended_action_base") or "")
        pol_m = str(((engine2_ml or {}).get("effort_rl_summary") or {}).get("policy_mode") or "CONSERVATIVE_RULE_FALLBACK")
        if pol_m == "CONSERVATIVE_RULE_FALLBACK":
            if s_quad == "Q3_FATIGUE_COLLAPSE" and rec_act == "A3_STARTER_FULL":
                rec_act = "A1_BENCH_SUB" if not severe_drop else "A2_STARTER_TACTICAL_CAP"
                if prot_gain <= 0.0:
                    prot_gain = 0.08
            elif s_quad in ("Q2_OVERLOAD_RISK", "Q4_NON_LOAD_DECLINE"):
                # Starter selected into projected_xi under Q2/Q4 receives 60m tactical cap (coherent with §4.1 minutes)
                if rec_act in ("A3_STARTER_FULL", "A0_REST", "A1_BENCH_SUB"):
                    rec_act = "A2_STARTER_TACTICAL_CAP"
                if prot_gain <= 0.0:
                    prot_gain = round(max(0.02, (72.0 - min(s_exp_phys, 70.0)) * 0.004), 4)
            elif s_base_act == "A2_STARTER_TACTICAL_CAP" and rec_act == "A3_STARTER_FULL" and not severe_drop:
                rec_act = "A2_STARTER_TACTICAL_CAP"
                if prot_gain <= 0.0:
                    prot_gain = 0.02
            elif s_quad == "Q1_FRESH_STRONG" and s_fresh >= 72.0 and s_exp_phys >= 65.0:
                if s_base_act == "A3_STARTER_FULL" and prot_gain < 0.025:
                    rec_act = "A3_STARTER_FULL"
                elif rec_act in ("A0_REST", "A1_BENCH_SUB"):
                    rec_act = "A2_STARTER_TACTICAL_CAP" if prot_gain >= 0.025 else "A3_STARTER_FULL"

        cf_next = dict(ml_s.get("counterfactual_freshness_next") or {})

        slot_row["rl_recommended_action"] = rec_act
        slot_row["rl_protection_gain"] = prot_gain
        slot_row["qualified_backup_available"] = bool(qual_avail)
        slot_row["replacement_player_name"] = bk_name
        slot_row["estimated_replacement_drop_pct"] = drop_pct
        slot_row["depth_warning_code"] = depth_warn
        slot_row["injury_excluded_start_share"] = float(_ctx_start_share.get(spid, slot_row.get("league_start_share", 0.0)))

        gov_row = {
            "player_id": spid,
            "player_name": str(slot_row["player_name"]),
            "slot_code": sc,
            "tactical_role": str(slot_row.get("tactical_role") or ""),
            "quadrant": s_quad,
            "readiness_score": float(slot_row.get("readiness_score") or 70.0),
            "expected_physical_score": s_exp_phys,
            "rl_q_eff": q_eff,
            "rl_recommended_action": rec_act,
            "rl_protection_gain": prot_gain,
            "qualified_backup_available": bool(qual_avail),
            "replacement_player_name": bk_name,
            "estimated_replacement_drop_pct": drop_pct,
            "depth_warning_code": depth_warn,
            "ifab_protection_rank": None,
            "counterfactual_freshness_next": cf_next,
        }
        rl_gov_players.append(gov_row)
        needs_prot = (
            rec_act in ("A2_STARTER_TACTICAL_CAP", "A1_BENCH_SUB", "A0_REST")
            or s_quad in ("Q2_OVERLOAD_RISK", "Q3_FATIGUE_COLLAPSE", "Q4_NON_LOAD_DECLINE")
            or prot_gain >= 0.015
        )
        if needs_prot:
            a2_candidates.append(gov_row)

    # Enforce IFAB 5-sub practical governance: Top-3 mandatory protection slots + <=5 total A2 priority cap
    a2_candidates.sort(key=lambda x: (-float(x["rl_protection_gain"]), float(x["expected_physical_score"])))
    a2_priority_list = a2_candidates[:5]
    ifab_top3 = a2_priority_list[:3]
    top3_pids = {int(x["player_id"]): idx + 1 for idx, x in enumerate(ifab_top3)}
    cap5_pids = {int(x["player_id"]) for x in a2_priority_list}
    for g_row in rl_gov_players:
        gpid = int(g_row["player_id"])
        if gpid in top3_pids:
            g_row["ifab_protection_rank"] = top3_pids[gpid]
        elif g_row["rl_recommended_action"] == "A2_STARTER_TACTICAL_CAP" and gpid not in cap5_pids:
            # Cap A2 starters strictly <= 5 to respect IFAB 5-sub ceiling
            g_row["rl_recommended_action"] = "A3_STARTER_FULL"
    for slot_row in projected_xi:
        spid = int(slot_row["player_id"])
        slot_row["ifab_protection_rank"] = top3_pids.get(spid)
        if slot_row.get("rl_recommended_action") == "A2_STARTER_TACTICAL_CAP" and spid not in cap5_pids:
            slot_row["rl_recommended_action"] = "A3_STARTER_FULL"

    rl_rotation_governance = {
        "available": len(rl_gov_players) > 0,
        "policy_mode": str(((engine2_ml or {}).get("effort_rl_summary") or {}).get("policy_mode") or "CONSERVATIVE_RULE_FALLBACK"),
        "ifab_max_subs": 5,
        "ifab_reserved_tactical_subs": 2,
        "ifab_top3_protection_slots": [
            {
                "rank": idx + 1,
                "player_id": int(x["player_id"]),
                "player_name": x["player_name"],
                "slot_code": x["slot_code"],
                "rl_recommended_action": x["rl_recommended_action"],
                "rl_protection_gain": x["rl_protection_gain"],
                "replacement_player_name": x["replacement_player_name"],
                "estimated_replacement_drop_pct": x["estimated_replacement_drop_pct"],
                "depth_warning_code": x["depth_warning_code"],
            }
            for idx, x in enumerate(ifab_top3)
        ],
        "a2_priority_list": [
            {
                "player_id": int(x["player_id"]),
                "player_name": x["player_name"],
                "slot_code": x["slot_code"],
                "rl_recommended_action": x["rl_recommended_action"],
                "rl_protection_gain": x["rl_protection_gain"],
                "replacement_player_name": x["replacement_player_name"],
                "estimated_replacement_drop_pct": x["estimated_replacement_drop_pct"],
                "depth_warning_code": x["depth_warning_code"],
            }
            for x in a2_priority_list
        ],
        "players": rl_gov_players,
    }

    rotated_pid_set = {int(x["player_id"]) for x in rotated_out_healthy}
    # Sort bench with strategically rotated starters cleanly visible at the top
    projected_bench.sort(
        key=lambda c: (
            0 if int(c["player_id"]) in rotated_pid_set else 1,
            -c["recent_start_affinity"],
            -c["quality_score"],
            -c["readiness_score"],
        )
    )

    avail_full_xi_slim = [
        {
            "player_id": int(r["player_id"]),
            "player_name": str(r["player_name"]),
            "slot_code": str(r["slot_code"]),
            "expected_role": str(r["expected_role"]),
            "position_line": str(r.get("position_line") or ""),
            "pos_x": round(float(r.get("pos_x", 0.5)), 3),
            "pos_y": round(float(r.get("pos_y", 0.5)), 3),
            "p_start": round(float(r.get("p_start", 0.8)), 3),
            "readiness_score": round(float(r.get("readiness_score", 75.0)), 1),
        }
        for r in available_full_strength_xi
    ]
    rotation_swap_ledger: List[Dict[str, Any]] = []
    for sl_code, fs_r in avail_nr_by_slot.items():
        pr_r = proj_by_slot.get(sl_code)
        if pr_r is not None and int(fs_r["player_id"]) != int(pr_r["player_id"]):
            rotation_swap_ledger.append(
                {
                    "slot_code": str(sl_code),
                    "expected_role": str(fs_r.get("expected_role") or ""),
                    "full_strength_player_id": int(fs_r["player_id"]),
                    "full_strength_player_name": str(fs_r["player_name"]),
                    "projected_player_id": int(pr_r["player_id"]),
                    "projected_player_name": str(pr_r["player_name"]),
                    "swap_reason_code": "CUP_OR_CONGESTION_ROTATION" if rot_prop >= 0.35 else "READINESS_OR_MATCHUP_SWAP",
                }
            )

    payload = {
        "available": len(projected_xi) == 11,
        "team_id": tid,
        "formation": str(target_formation or ""),
        "target_competition_tier": target_tier,
        "slot_learning_source": slot_source,
        "rotation_propensity_applied": round(rot_prop, 3),
        "qualified_rotation_depth_available": bool(qualified_rotation_depth_available),
        "projected_xi": projected_xi,
        "available_full_strength_xi": avail_full_xi_slim,
        "rotation_swap_ledger": rotation_swap_ledger,
        "projected_bench": [
            {
                "player_id": int(b["player_id"]),
                "player_name": str(b["player_name"]),
                "position_line": str(b["position_line"]),
                "tactical_role": str(b["tactical_role"]),
                "readiness_score": round(float(b["readiness_score"]), 1),
                "risk_tier": str(b["risk_tier"]),
                "recent_start_affinity": round(float(b["recent_start_affinity"]), 3),
                "league_start_share": round(float(b.get("league_start_share", 0.0)), 3),
                "rating_avg": round(float(b["rating_avg"]), 2),
                "age": int(b.get("age") or 26),
                "is_strategic_rotated_starter": int(b["player_id"]) in rotated_pid_set,
            }
            for b in projected_bench[:9]
        ],
        "unavailable_ledger": unavailable_ledger,
        "missing_first_choice_starters": missing_starters,
        "rotated_out_healthy_starters": rotated_out_healthy,
        "rl_rotation_governance": rl_rotation_governance,
        "personnel_impact": {
            "attack_mod": round(1.0 + att_mod_delta, 4),
            "defense_mod": round(1.0 + def_mod_delta, 4),
            "attack_delta": att_mod_delta,
            "defense_delta": def_mod_delta,
            "missing_starter_count": len(missing_starters),
            "total_unavailable_count": len(unavailable_ledger),
        },
        "rotation_lineup_impact": {
            "attack_mod": round(1.0 + rot_att_delta, 4),
            "defense_mod": round(1.0 + rot_def_delta, 4),
            "attack_delta": rot_att_delta,
            "defense_delta": rot_def_delta,
            "rotated_starter_count": len(rotated_out_healthy),
        },
    }
    return payload, factors
