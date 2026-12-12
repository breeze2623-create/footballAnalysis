from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional

from src.common.logging_setup import get_logger
from src.common.paths import get_snapshots_dir

logger = get_logger("storage.snapshot_store")


def _safe_slug(val: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", str(val or "").strip().lower()).strip("_") or "unknown"


def _parse_iso_naive(val: Any) -> Optional[datetime]:
    if val is None or val == "":
        return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=None)
    try:
        return datetime.fromisoformat(str(val).replace("Z", "")).replace(tzinfo=None)
    except Exception:
        return None


def _is_valid_pre_kickoff_snapshot(
    doc: Dict[str, Any],
    target_kickoff_utc: Optional[str] = None,
) -> bool:
    """Strictly reject any snapshot saved at or after kickoff (prevents post-kickoff leakage)."""
    saved_dt = _parse_iso_naive(doc.get("saved_utc"))
    if saved_dt is None:
        return False
    fx_ko = _parse_iso_naive((doc.get("fixture") or {}).get("kickoff_utc"))
    tgt_ko = _parse_iso_naive(target_kickoff_utc)
    if fx_ko is not None and saved_dt >= fx_ko:
        return False
    if tgt_ko is not None and saved_dt >= tgt_ko:
        return False
    return True


class PreMatchSnapshotStore:
    """
    Persistent frozen Pre-Match Forecast Snapshot repository under `database/snapshots/pre_match/`.
    Allows Post-Match Reviews to audit real historical forecasts saved BEFORE kickoff
    (protected from `cache --action clear`), strictly rejecting post-kickoff leakage.
    """

    def __init__(self, snapshots_dir: Optional[Path] = None):
        self.snapshots_dir = Path(snapshots_dir) if snapshots_dir is not None else get_snapshots_dir()
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

    def _match_path(self, team_key: str, match_id: int) -> Path:
        return self.snapshots_dir / f"{_safe_slug(team_key)}_match_{int(match_id)}.json"

    def _fallback_path(self, team_key: str, opponent_id: Optional[int], opponent_name: str, kickoff_utc: Optional[str]) -> Path:
        opp_tag = f"opp{int(opponent_id)}" if opponent_id else _safe_slug(opponent_name)
        date_tag = str(kickoff_utc or "undated")[:10].replace("-", "")
        return self.snapshots_dir / f"{_safe_slug(team_key)}_{opp_tag}_{date_tag}.json"

    def save_snapshot(
        self,
        team_key: str,
        preview_payload: Dict[str, Any],
        match_id: Optional[int] = None,
        as_of_utc: Optional[datetime] = None,
    ) -> Optional[Path]:
        if not isinstance(preview_payload, dict) or not preview_payload.get("available"):
            return None

        fx = preview_payload.get("fixture", {})
        mid = match_id if match_id is not None else fx.get("match_id")
        opp_id = fx.get("opponent_id")
        opp_name = str(fx.get("opponent") or "")
        ko_utc = fx.get("kickoff_utc")

        effective_saved_dt = (
            as_of_utc.replace(tzinfo=None)
            if as_of_utc is not None
            else datetime.now(timezone.utc).replace(tzinfo=None)
        )
        ko_dt = _parse_iso_naive(ko_utc)
        target = self._match_path(team_key, int(mid)) if mid else self._fallback_path(team_key, opp_id, opp_name, ko_utc)

        # Zero-leakage write guard: require a concrete future kickoff timestamp; never persist
        # undated ad-hoc simulations or post-kickoff runs as frozen pre-match forecasts.
        if ko_dt is None:
            logger.warning(
                "Skipping undated pre-match snapshot write for %s (missing kickoff_utc)",
                target.name,
            )
            return None
        if effective_saved_dt >= ko_dt:
            logger.warning(
                "Skipping post-kickoff pre-match snapshot write for %s (saved=%s >= kickoff=%s)",
                target.name,
                effective_saved_dt.isoformat(),
                ko_dt.isoformat(),
            )
            return None

        snap = {
            "snapshot_version": "3.2",
            "saved_utc": effective_saved_dt.isoformat(),
            "team_key": team_key,
            "match_id": int(mid) if mid else None,
            "fixture": fx,
            "match_expected": preview_payload.get("match_expected"),
            "scoreline_forecast": preview_payload.get("scoreline_forecast"),
            "tactical_matchup": {
                "match_tone_label": (preview_payload.get("tactical_matchup") or {}).get("match_tone_label"),
                "our_tactical_keys": (preview_payload.get("tactical_matchup") or {}).get("our_tactical_keys", []),
                "opponent_threat_keys": (preview_payload.get("tactical_matchup") or {}).get("opponent_threat_keys", []),
            },
            "broadcaster_cue_sheet": preview_payload.get("broadcaster_cue_sheet"),
            "player_expectations_summary": [
                {
                    "player_id": p.get("player_id"),
                    "player_name": p.get("player_name"),
                    "line": p.get("line"),
                    "projected_role_status": p.get("projected_role_status"),
                    "expected_mins": p.get("expected_mins"),
                    "exp_rating": p.get("exp_rating"),
                    "exp_xg": p.get("exp_xg"),
                    "exp_xa": p.get("exp_xa"),
                    "exp_xgot_faced": p.get("exp_xgot_faced"),
                    "ml_readiness_score": p.get("ml_readiness_score"),
                }
                for p in (preview_payload.get("player_dossier") or {}).get("all_players", [])
            ],
            "pre_match_readiness_context": preview_payload.get("pre_match_readiness_context"),
            "prediction_ledger": preview_payload.get("prediction_ledger"),
        }

        target.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Saved pre-match forecast snapshot: %s", target.name)
        return target

    def load_snapshot(
        self,
        team_key: str,
        match_id: Optional[int] = None,
        opponent_id: Optional[int] = None,
        opponent_name: str = "",
        kickoff_utc: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        if match_id:
            p = self._match_path(team_key, int(match_id))
            if p.exists():
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                    if not _is_valid_pre_kickoff_snapshot(data, target_kickoff_utc=kickoff_utc):
                        logger.warning(
                            "Rejected post-kickoff snapshot %s (saved_utc=%s vs kickoff=%s)",
                            p.name,
                            data.get("saved_utc"),
                            kickoff_utc or (data.get("fixture") or {}).get("kickoff_utc"),
                        )
                    else:
                        data["_snapshot_path"] = str(p)
                        return data
                except Exception as e:
                    logger.warning("Failed reading pre-match snapshot %s: %s", p.name, e)

        if opponent_id or opponent_name:
            fb = self._fallback_path(team_key, opponent_id, opponent_name, kickoff_utc)
            if fb.exists():
                try:
                    data = json.loads(fb.read_text(encoding="utf-8"))
                    if not _is_valid_pre_kickoff_snapshot(data, target_kickoff_utc=kickoff_utc):
                        logger.warning("Rejected post-kickoff fallback snapshot %s", fb.name)
                    else:
                        data["_snapshot_path"] = str(fb)
                        return data
                except Exception as e:
                    logger.warning("Failed reading fallback snapshot %s: %s", fb.name, e)

        # Secondary scan for matching opponent_id and kickoff date within +-2 days
        if kickoff_utc and (opponent_id or opponent_name):
            target_dt = _parse_iso_naive(kickoff_utc)
            if target_dt is None:
                return None
            prefix = f"{_safe_slug(team_key)}_"
            for cand in sorted(self.snapshots_dir.glob(f"{prefix}*.json"), reverse=True):
                try:
                    doc = json.loads(cand.read_text(encoding="utf-8"))
                    if not _is_valid_pre_kickoff_snapshot(doc, target_kickoff_utc=kickoff_utc):
                        continue
                    fx = doc.get("fixture") or {}
                    opp_match = (
                        (opponent_id and fx.get("opponent_id") == int(opponent_id))
                        or (opponent_name and str(fx.get("opponent", "")).strip().lower() == opponent_name.strip().lower())
                    )
                    if not opp_match:
                        continue
                    c_dt = _parse_iso_naive(fx.get("kickoff_utc"))
                    if c_dt is not None and abs((target_dt - c_dt).total_seconds()) <= 86400 * 2:
                        doc["_snapshot_path"] = str(cand)
                        return doc
                except Exception:
                    continue
        return None
