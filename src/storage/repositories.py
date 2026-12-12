from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

import duckdb
import pandas as pd

from src.contracts.intent_protocol import AvailabilityStatus
from src.storage.duckdb_client import compute_db_fingerprint, upsert_many, upsert_row


def _norm_player_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().strip().split())



class MatchRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def get_team_matches(self, team_id: int, ascending: bool = True) -> pd.DataFrame:
        order = "ASC" if ascending else "DESC"
        return self.conn.execute(
            f"SELECT * FROM fact_matches_all_comps WHERE team_id = ? ORDER BY kickoff_utc {order}",
            [int(team_id)],
        ).df()

    def get_team_matches_before(self, team_id: int, before_utc: datetime, ascending: bool = True) -> pd.DataFrame:
        order = "ASC" if ascending else "DESC"
        cut = before_utc.replace(tzinfo=None)
        return self.conn.execute(
            f"SELECT * FROM fact_matches_all_comps WHERE team_id = ? AND kickoff_utc < ? ORDER BY kickoff_utc {order}",
            [int(team_id), cut],
        ).df()

    def get_team_recent_contexts(
        self,
        team_id: int,
        limit: int = 8,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Read recent match contexts for any team_id (preferring full `fact_matches_all_comps`
        when populated, otherwise `fact_team_match_context` from corpus DB).
        """
        tid = int(team_id)
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            df = self.conn.execute(
                f"SELECT * FROM {tbl} WHERE team_id = ? AND kickoff_utc < ? ORDER BY kickoff_utc DESC LIMIT ?",
                [tid, cut, int(limit)],
            ).df()
        else:
            df = self.conn.execute(
                f"SELECT * FROM {tbl} WHERE team_id = ? ORDER BY kickoff_utc DESC LIMIT ?",
                [tid, int(limit)],
            ).df()
        return df.sort_values("kickoff_utc", ascending=True).reset_index(drop=True) if not df.empty else df

    def get_match_context_for_team(self, match_id: int, team_id: int) -> pd.DataFrame:
        mid, tid = int(match_id), int(team_id)
        df = self.conn.execute(
            "SELECT * FROM fact_matches_all_comps WHERE match_id = ? AND team_id = ?",
            [mid, tid],
        ).df()
        if not df.empty:
            return df
        return self.conn.execute(
            "SELECT * FROM fact_team_match_context WHERE match_id = ? AND team_id = ?",
            [mid, tid],
        ).df()

    def get_head_to_head(
        self,
        team_id: int,
        opponent_id: int,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            return self.conn.execute(
                "SELECT * FROM fact_matches_all_comps WHERE team_id = ? AND opponent_id = ? AND kickoff_utc < ? ORDER BY kickoff_utc ASC",
                [int(team_id), int(opponent_id), cut],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_matches_all_comps WHERE team_id = ? AND opponent_id = ? ORDER BY kickoff_utc ASC",
            [int(team_id), int(opponent_id)],
        ).df()

    def get_match_shots(self, match_id: int) -> pd.DataFrame:
        return self.conn.execute(
            "SELECT * FROM fact_shot_events WHERE match_id = ?",
            [int(match_id)],
        ).df()

    def get_team_shots(self, team_id: int) -> pd.DataFrame:
        return self.conn.execute(
            "SELECT * FROM fact_shot_events WHERE match_id IN "
            "(SELECT match_id FROM fact_matches_all_comps WHERE team_id = ?)",
            [int(team_id)],
        ).df()

    def get_team_shots_before(self, team_id: int, before_utc: datetime) -> pd.DataFrame:
        cut = before_utc.replace(tzinfo=None)
        return self.conn.execute(
            "SELECT * FROM fact_shot_events WHERE match_id IN "
            "(SELECT match_id FROM fact_matches_all_comps WHERE team_id = ? AND kickoff_utc < ? AND imputed_flag = 0)",
            [int(team_id), cut],
        ).df()

    def get_team_penalty_xg_by_player_match(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
    ) -> Dict[Tuple[int, int], float]:
        """Return {(match_id, player_id): penalty_xg_sum} strictly from fact_shot_events (empty dict when unavailable)."""
        tid = int(team_id)
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            df = self.conn.execute(
                """
                SELECT s.match_id, s.player_id, SUM(COALESCE(s.xg, 0.0)) AS pen_xg
                FROM fact_shot_events s
                JOIN fact_matches_all_comps m ON s.match_id = m.match_id AND s.team_id = m.team_id
                WHERE s.team_id = ? AND m.kickoff_utc < ?
                  AND (COALESCE(s.is_penalty, FALSE) = TRUE OR LOWER(COALESCE(s.situation, '')) = 'penalty')
                GROUP BY s.match_id, s.player_id
                """,
                [tid, cut],
            ).df()
        else:
            df = self.conn.execute(
                """
                SELECT match_id, player_id, SUM(COALESCE(xg, 0.0)) AS pen_xg
                FROM fact_shot_events
                WHERE team_id = ?
                  AND (COALESCE(is_penalty, FALSE) = TRUE OR LOWER(COALESCE(situation, '')) = 'penalty')
                GROUP BY match_id, player_id
                """,
                [tid],
            ).df()
        if df.empty:
            return {}
        return {
            (int(r["match_id"]), int(r["player_id"])): float(r["pen_xg"] or 0.0)
            for _, r in df.iterrows()
            if pd.notna(r.get("match_id")) and pd.notna(r.get("player_id"))
        }

    def get_match_weather(self, match_id: int) -> Optional[Dict[str, Any]]:
        df = self.conn.execute(
            "SELECT * FROM fact_match_weather WHERE match_id = ?",
            [int(match_id)],
        ).df()
        if df.empty:
            return None
        r = df.iloc[0]
        return {
            "temperature": float(r["temperature"]) if pd.notna(r["temperature"]) else None,
            "relative_humidity": float(r["relative_humidity"]) if pd.notna(r["relative_humidity"]) else None,
            "precipitation": float(r["precipitation"]) if pd.notna(r["precipitation"]) else None,
            "wind_speed": float(r["wind_speed"]) if pd.notna(r["wind_speed"]) else None,
            "description": str(r["description"] or ""),
        }

    def get_weather_map(self) -> Dict[int, Dict[str, Any]]:
        """Bulk fetch weather dictionary keyed by match_id (avoids N+1 queries)."""
        df = self.conn.execute("SELECT * FROM fact_match_weather").df()
        if df.empty:
            return {}
        out: Dict[int, Dict[str, Any]] = {}
        for _, r in df.iterrows():
            mid = int(r["match_id"])
            out[mid] = {
                "temperature": float(r["temperature"]) if pd.notna(r["temperature"]) else None,
                "relative_humidity": float(r["relative_humidity"]) if pd.notna(r["relative_humidity"]) else None,
                "precipitation": float(r["precipitation"]) if pd.notna(r["precipitation"]) else None,
                "wind_speed": float(r["wind_speed"]) if pd.notna(r["wind_speed"]) else None,
                "description": str(r["description"] or ""),
            }
        return out

    def get_upcoming_fixture(self, team_id: int) -> pd.DataFrame:
        return self.conn.execute(
            "SELECT * FROM meta_upcoming_fixture WHERE team_id = ?",
            [int(team_id)],
        ).df()

    def count_team_matches(self, team_id: int) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [int(team_id)],
        ).fetchone()[0])

    def count_team_shots(self, team_id: int) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM fact_shot_events WHERE team_id = ?",
            [int(team_id)],
        ).fetchone()[0])

    def count_corpus_matches(self) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(DISTINCT match_id) FROM fact_team_match_context"
        ).fetchone()[0])

    def upsert_match(self, row: Dict[str, Any]) -> None:
        upsert_row(self.conn, "fact_matches_all_comps", row)

    def upsert_team_context(self, row: Dict[str, Any]) -> None:
        upsert_row(self.conn, "fact_team_match_context", row)

    def upsert_weather(self, row: Dict[str, Any]) -> None:
        upsert_row(self.conn, "fact_match_weather", row)

    def upsert_shots(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_shot_events", rows)

    def upsert_upcoming_fixture(self, row: Dict[str, Any]) -> None:
        upsert_row(self.conn, "meta_upcoming_fixture", row)

    def get_all_valid_contexts(
        self,
        fallback_team_id: Optional[int] = None,
        competition_id: Optional[int] = None,
        competition_name_like: Optional[str] = None,
        since_utc: Optional[datetime] = None,
        until_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Return all valid (imputed_flag=0) team-match contexts ordered chronologically.
        Prefers full-granularity `fact_matches_all_comps` when populated (e.g. master historical lake),
        otherwise reads `fact_team_match_context`.
        """
        n_primary = int(self.conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps WHERE imputed_flag = 0").fetchone()[0])
        n_ctx = int(self.conn.execute("SELECT COUNT(*) FROM fact_team_match_context WHERE imputed_flag = 0").fetchone()[0])
        if n_primary > 0 and n_primary >= n_ctx:
            tbl = "fact_matches_all_comps"
        elif n_ctx > 0:
            tbl = "fact_team_match_context"
        elif fallback_team_id is not None:
            df = self.get_team_matches(int(fallback_team_id), ascending=True)
            df = df[df["imputed_flag"] == 0].copy() if not df.empty else df
            if since_utc is not None and not df.empty:
                df = df[pd.to_datetime(df["kickoff_utc"]) >= since_utc.replace(tzinfo=None)]
            if until_utc is not None and not df.empty:
                df = df[pd.to_datetime(df["kickoff_utc"]) <= until_utc.replace(tzinfo=None)]
            return df
        else:
            return pd.DataFrame()

        conds = ["imputed_flag = 0"]
        params: list[Any] = []
        if competition_id is not None and int(competition_id) > 0:
            if competition_name_like:
                conds.append("(competition_id = ? OR LOWER(COALESCE(competition, '')) LIKE ?)")
                params.extend([int(competition_id), f"%{competition_name_like.lower()}%"])
            else:
                conds.append("competition_id = ?")
                params.append(int(competition_id))
        elif competition_name_like:
            conds.append("LOWER(COALESCE(competition, '')) LIKE ?")
            params.append(f"%{competition_name_like.lower()}%")
        if since_utc is not None:
            conds.append("kickoff_utc >= ?")
            params.append(since_utc.replace(tzinfo=None))
        if until_utc is not None:
            conds.append("kickoff_utc <= ?")
            params.append(until_utc.replace(tzinfo=None))

        where_sql = " AND ".join(conds)
        return self.conn.execute(
            f"SELECT * FROM {tbl} WHERE {where_sql} ORDER BY kickoff_utc ASC, match_id ASC, team_id ASC",
            params,
        ).df()

    def upsert_match_half_stats(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_match_half_stats", rows)

    def get_team_half_stats(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        where = "WHERE team_id = ?"
        params: list[Any] = [int(team_id)]
        if before_utc is not None:
            where += " AND kickoff_utc < ?"
            params.append(before_utc.replace(tzinfo=None))
        lim_sql = f" LIMIT {int(limit)}" if limit is not None else ""
        return self.conn.execute(
            f"SELECT * FROM fact_match_half_stats {where} ORDER BY kickoff_utc DESC{lim_sql}",
            params,
        ).df()

    def get_all_half_stats(self, before_utc: Optional[datetime] = None) -> pd.DataFrame:
        if before_utc is not None:
            return self.conn.execute(
                "SELECT * FROM fact_match_half_stats WHERE kickoff_utc < ? ORDER BY kickoff_utc ASC, match_id ASC, team_id ASC",
                [before_utc.replace(tzinfo=None)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_match_half_stats ORDER BY kickoff_utc ASC, match_id ASC, team_id ASC"
        ).df()

    def upsert_referee_venue(self, row: Dict[str, Any]) -> None:
        upsert_row(self.conn, "fact_match_referee_venue", row)

    def get_referee_venue(self, match_id: int) -> Optional[Dict[str, Any]]:
        df = self.conn.execute(
            "SELECT * FROM fact_match_referee_venue WHERE match_id = ?",
            [int(match_id)],
        ).df()
        if df.empty:
            return None
        return df.iloc[0].to_dict()

    def get_referee_venue_map(self) -> Dict[int, Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM fact_match_referee_venue").df()
        if df.empty:
            return {}
        return {int(r["match_id"]): r.to_dict() for _, r in df.iterrows()}

    def upsert_pre_odds(self, row: Dict[str, Any]) -> None:
        upsert_row(self.conn, "fact_match_pre_odds", row)

    def get_pre_odds_map(self) -> Dict[int, Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM fact_match_pre_odds").df()
        if df.empty:
            return {}
        return {int(r["match_id"]): r.to_dict() for _, r in df.iterrows()}

    def get_match_pre_odds(self, match_id: int) -> Optional[Dict[str, Any]]:
        df = self.conn.execute(
            "SELECT * FROM fact_match_pre_odds WHERE match_id = ?",
            [int(match_id)],
        ).df()
        if df.empty:
            return None
        return df.iloc[0].to_dict()

    def upsert_timeline_events(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_match_timeline_events", rows)

    def get_match_timeline_events(self, match_id: int) -> pd.DataFrame:
        return self.conn.execute(
            """
            SELECT * FROM fact_match_timeline_events
            WHERE match_id = ?
            ORDER BY period ASC, minute ASC, COALESCE(overload_minute, 0) ASC, event_seq ASC
            """,
            [int(match_id)],
        ).df()

    def get_all_timeline_events(self, match_ids: Optional[Sequence[int]] = None) -> pd.DataFrame:
        if match_ids is not None:
            mids = sorted({int(m) for m in match_ids if m is not None})
            if not mids:
                return pd.DataFrame()
            placeholders = ",".join("?" for _ in mids)
            return self.conn.execute(
                f"""
                SELECT * FROM fact_match_timeline_events
                WHERE match_id IN ({placeholders})
                ORDER BY match_id ASC, period ASC, minute ASC, COALESCE(overload_minute, 0) ASC, event_seq ASC
                """,
                mids,
            ).df()
        return self.conn.execute(
            """
            SELECT * FROM fact_match_timeline_events
            ORDER BY match_id ASC, period ASC, minute ASC, COALESCE(overload_minute, 0) ASC, event_seq ASC
            """
        ).df()

    def get_timeline_match_ids(self) -> set[int]:
        rows = self.conn.execute("SELECT DISTINCT match_id FROM fact_match_timeline_events").fetchall()
        return {int(r[0]) for r in rows if r and r[0] is not None}



class PlayerRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def get_team_appearances(self, team_id: int, only_played: bool = False) -> pd.DataFrame:
        tid = int(team_id)
        extra = "AND p.minutes_played > 0" if only_played else ""
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        return self.conn.execute(
            f"""
            SELECT p.* EXCLUDE (player_name),
                   COALESCE(NULLIF(dm.player_name, ''), p.player_name) AS player_name,
                   m.kickoff_utc,
                   COALESCE(m.competition_id, 0) AS competition_id,
                   COALESCE(m.competition, '') AS competition
            FROM fact_player_match p
            LEFT JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
            LEFT JOIN dim_players_master dm ON p.player_id = dm.player_id
            WHERE p.team_id = ? {extra}
            ORDER BY COALESCE(m.kickoff_utc, TIMESTAMP '1970-01-01') ASC, p.match_id ASC, p.player_id ASC
            """,
            [tid],
        ).df()

    def get_match_players(
        self,
        match_id: int,
        team_id: Optional[int] = None,
        only_played: bool = False,
    ) -> pd.DataFrame:
        conds = ["p.match_id = ?"]
        params: list[Any] = [int(match_id)]
        if team_id is not None:
            conds.append("p.team_id = ?")
            params.append(int(team_id))
        if only_played:
            conds.append("p.minutes_played > 0")
        where = " AND ".join(conds)
        return self.conn.execute(
            f"""
            SELECT p.* EXCLUDE (player_name),
                   COALESCE(NULLIF(dm.player_name, ''), p.player_name) AS player_name
            FROM fact_player_match p
            LEFT JOIN dim_players_master dm ON p.player_id = dm.player_id
            WHERE {where}
            ORDER BY p.is_starter DESC, p.minutes_played DESC, p.player_id ASC
            """,
            params,
        ).df()

    def get_team_player_history_before(
        self,
        team_id: int,
        before_utc: datetime,
        only_played: bool = True,
    ) -> pd.DataFrame:
        """Strictly causal historical player match records with kickoff_utc < before_utc."""
        tid = int(team_id)
        cut = before_utc.replace(tzinfo=None)
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        extra = "AND p.minutes_played > 0" if only_played else ""
        return self.conn.execute(
            f"""
            SELECT p.* EXCLUDE (player_name),
                   COALESCE(NULLIF(dm.player_name, ''), p.player_name) AS player_name,
                   m.kickoff_utc, m.opponent_name,
                   COALESCE(m.competition_id, 0) AS competition_id,
                   COALESCE(m.competition, '') AS competition,
                   m.is_home, m.imputed_flag
            FROM fact_player_match p
            JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
            LEFT JOIN dim_players_master dm ON p.player_id = dm.player_id
            WHERE p.team_id = ? AND m.kickoff_utc < ? {extra}
            ORDER BY m.kickoff_utc ASC, p.match_id ASC, p.player_id ASC
            """,
            [tid, cut],
        ).df()

    def get_recent_team_players(
        self,
        team_id: int,
        limit_matches: int = 8,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Load player appearances from the last `limit_matches` matches of `team_id` (optionally strictly before `before_utc`)."""
        tid = int(team_id)
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            return self.conn.execute(
                f"""
                WITH recent_m AS (
                    SELECT match_id, team_id, kickoff_utc, opponent_name,
                           COALESCE(competition_id, 0) AS competition_id,
                           COALESCE(competition, '') AS competition
                    FROM {tbl}
                    WHERE team_id = ? AND kickoff_utc < ?
                    ORDER BY kickoff_utc DESC
                    LIMIT ?
                )
                SELECT p.* EXCLUDE (player_name),
                       COALESCE(NULLIF(dm.player_name, ''), p.player_name) AS player_name,
                       rm.kickoff_utc, rm.opponent_name, rm.competition_id, rm.competition
                FROM fact_player_match p
                JOIN recent_m rm ON p.match_id = rm.match_id AND p.team_id = rm.team_id
                LEFT JOIN dim_players_master dm ON p.player_id = dm.player_id
                ORDER BY rm.kickoff_utc ASC, p.is_starter DESC, p.minutes_played DESC
                """,
                [tid, cut, int(limit_matches)],
            ).df()
        return self.conn.execute(
            f"""
            WITH recent_m AS (
                SELECT match_id, team_id, kickoff_utc, opponent_name,
                       COALESCE(competition_id, 0) AS competition_id,
                       COALESCE(competition, '') AS competition
                FROM {tbl}
                WHERE team_id = ?
                ORDER BY kickoff_utc DESC
                LIMIT ?
            )
            SELECT p.* EXCLUDE (player_name),
                   COALESCE(NULLIF(dm.player_name, ''), p.player_name) AS player_name,
                   rm.kickoff_utc, rm.opponent_name, rm.competition_id, rm.competition
            FROM fact_player_match p
            JOIN recent_m rm ON p.match_id = rm.match_id AND p.team_id = rm.team_id
            LEFT JOIN dim_players_master dm ON p.player_id = dm.player_id
            ORDER BY rm.kickoff_utc ASC, p.is_starter DESC, p.minutes_played DESC
            """,
            [tid, int(limit_matches)],
        ).df()

    def get_latest_unavailable(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch unavailable (injured/suspended) players from the team's most recent recorded match."""
        tid = int(team_id)
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            row = self.conn.execute(
                f"SELECT match_id FROM {tbl} WHERE team_id = ? AND kickoff_utc < ? ORDER BY kickoff_utc DESC LIMIT 1",
                [tid, cut],
            ).fetchone()
        else:
            row = self.conn.execute(
                f"SELECT match_id FROM {tbl} WHERE team_id = ? ORDER BY kickoff_utc DESC LIMIT 1",
                [tid],
            ).fetchone()
        if not row:
            return pd.DataFrame()
        return self.conn.execute(
            "SELECT * FROM fact_player_unavailable WHERE match_id = ? AND team_id = ?",
            [int(row[0]), tid],
        ).df()

    def get_match_unavailable(self, match_id: int, team_id: Optional[int] = None) -> pd.DataFrame:
        if team_id is not None:
            return self.conn.execute(
                "SELECT * FROM fact_player_unavailable WHERE match_id = ? AND team_id = ?",
                [int(match_id), int(team_id)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_player_unavailable WHERE match_id = ?",
            [int(match_id)],
        ).df()

    def count_team_appearances(self, team_id: int) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM fact_player_match WHERE team_id = ?",
            [int(team_id)],
        ).fetchone()[0])

    def count_all_rows(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM fact_player_match").fetchone()[0])

    def count_played_rows(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE minutes_played > 0").fetchone()[0])

    def count_injured_sub_outs(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE injured_sub_out = TRUE").fetchone()[0])

    def count_injury_unavailable(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM fact_player_unavailable WHERE unavail_type = 'injury'").fetchone()[0])

    def get_unified_panel_tables(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load unified player-match panel + unavailable events + opponent baselines for Engine 2.5."""
        has_ctx = self.conn.execute("SELECT COUNT(*) FROM fact_team_match_context").fetchone()[0] > 0
        if has_ctx:
            ctx_sql = """
                SELECT match_id, team_id, opponent_id, opponent_name, competition,
                       COALESCE(competition_id, 0) AS competition_id, kickoff_utc,
                       is_home, goals_for, goals_against,
                       npxg_for, npxg_against, possession_pct, total_duels_density, is_extra_time,
                       red_card_mins_for, red_card_mins_against, total_mins, imputed_flag
                FROM fact_team_match_context
            """
        else:
            ctx_sql = """
                SELECT match_id, team_id, opponent_id, opponent_name, competition,
                       COALESCE(competition_id, 0) AS competition_id, kickoff_utc,
                       is_home, goals_for, goals_against,
                       npxg_for, npxg_against, possession_pct, total_duels_density, is_extra_time,
                       red_card_mins_for, red_card_mins_against, total_mins, imputed_flag
                FROM fact_matches_all_comps
            """

        df = self.conn.execute(f"""
            WITH mctx AS ({ctx_sql})
            SELECT p.*,
                   m.opponent_id, m.opponent_name, m.competition, m.competition_id, m.kickoff_utc, m.is_home,
                   m.goals_for, m.goals_against,
                   m.npxg_for AS team_match_npxg_for, m.npxg_against AS team_match_npxg_against,
                   m.possession_pct, m.total_duels_density, m.is_extra_time,
                   m.red_card_mins_for, m.red_card_mins_against, m.total_mins, m.imputed_flag,
                   w.temperature, w.relative_humidity, w.precipitation
            FROM fact_player_match p
            JOIN mctx m ON p.match_id = m.match_id AND p.team_id = m.team_id
            LEFT JOIN fact_match_weather w ON p.match_id = w.match_id
            ORDER BY m.kickoff_utc ASC, p.match_id ASC, p.player_id ASC
        """).df()

        df_unavail = self.conn.execute(f"""
            WITH mctx AS ({ctx_sql})
            SELECT u.match_id, u.team_id, u.player_id, u.player_name, u.age, u.unavail_type,
                   m.kickoff_utc
            FROM fact_player_unavailable u
            JOIN mctx m ON u.match_id = m.match_id AND u.team_id = m.team_id
            ORDER BY m.kickoff_utc ASC
        """).df()

        df_opp = self.conn.execute(
            "SELECT team_id, smoothed_xg_for_pm, smoothed_xg_against_pm FROM dim_opponent_baselines"
        ).df()
        return df, df_unavail, df_opp

    def upsert_player_matches(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_player_match", rows)

    def upsert_unavailable(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_player_unavailable", rows)

    def upsert_squad_availability(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_squad_availability", rows)

    def replace_squad_availability_for_source(
        self,
        team_id: int,
        source: str,
        rows: Sequence[Dict[str, Any]],
    ) -> int:
        """Atomically replace a team's live availability snapshot for a given source so recovered players are cleared."""
        self.conn.execute(
            "DELETE FROM fact_squad_availability WHERE team_id = ? AND source = ?",
            [int(team_id), str(source)],
        )
        return upsert_many(self.conn, "fact_squad_availability", rows) if rows else 0

    def get_squad_availability(self, team_id: int) -> pd.DataFrame:
        return self.conn.execute(
            "SELECT * FROM fact_squad_availability WHERE team_id = ? ORDER BY player_id ASC, source ASC",
            [int(team_id)],
        ).df()

    def upsert_players_master(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "dim_players_master", rows)

    def get_player_master_profiles(self, team_id: Optional[int] = None) -> Dict[int, Dict[str, Any]]:
        if team_id is not None:
            df = self.conn.execute(
                "SELECT * FROM dim_players_master WHERE latest_team_id = ?",
                [int(team_id)],
            ).df()
        else:
            df = self.conn.execute("SELECT * FROM dim_players_master").df()
        if df.empty:
            return {}
        return {int(r["player_id"]): r.to_dict() for _, r in df.iterrows() if pd.notna(r.get("player_id"))}

    def get_effective_availability(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
        include_live_squad: bool = True,
        ref_utc: Optional[datetime] = None,
        tm_club_id: Optional[int] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """
        Unified multi-source player availability truth table (V5.0):
        Merges:
          1. `fact_squad_availability` (FotMob live squad + lastLineupStats.unavailable, ONLY when `include_live_squad=True` and causal)
          2. Recent `fact_player_match.injured_sub_out` (within 14 days of ref_utc/latest match, where player has NOT played after)
          3. `fact_player_unavailable` from latest recorded match before `before_utc` (if player has NOT played after)
          4. `fact_injuries_meta` (Transfermarkt scraped injuries matched by normalized name, ONLY when `include_live_squad=True` and causal)

        Strict causality guarantee: when `before_utc` is specified (historical replay / Walk-Forward),
        set `include_live_squad=False` so future injury feeds NEVER leak backward in time.
        """
        tid = int(team_id)
        cut = before_utc.replace(tzinfo=None) if before_utc is not None else None
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"

        # Determine team's latest recorded match kickoff (strictly < cut if cut is set)
        if cut is not None:
            latest_row = self.conn.execute(
                f"SELECT match_id, kickoff_utc FROM {tbl} WHERE team_id = ? AND kickoff_utc < ? ORDER BY kickoff_utc DESC LIMIT 1",
                [tid, cut],
            ).fetchone()
        else:
            latest_row = self.conn.execute(
                f"SELECT match_id, kickoff_utc FROM {tbl} WHERE team_id = ? ORDER BY kickoff_utc DESC LIMIT 1",
                [tid],
            ).fetchone()

        latest_match_id = int(latest_row[0]) if latest_row and latest_row[0] is not None else None
        latest_ko: Optional[datetime] = None
        if latest_row and latest_row[1] is not None:
            latest_ko = latest_row[1].to_pydatetime() if isinstance(latest_row[1], pd.Timestamp) else latest_row[1]
            if latest_ko.tzinfo is not None:
                latest_ko = latest_ko.replace(tzinfo=None)

        effective_ref = ref_utc.replace(tzinfo=None) if ref_utc is not None else (cut or latest_ko)

        # Map each player_id -> latest kickoff_utc where they actually played (> 0 mins) before cut
        if cut is not None:
            played_rows = self.conn.execute(
                f"""
                SELECT p.player_id, MAX(m.kickoff_utc) AS last_played_utc, ANY_VALUE(p.player_name) AS pname
                FROM fact_player_match p
                JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
                WHERE p.team_id = ? AND p.minutes_played > 0 AND m.kickoff_utc < ?
                GROUP BY p.player_id
                """,
                [tid, cut],
            ).fetchall()
        else:
            played_rows = self.conn.execute(
                f"""
                SELECT p.player_id, MAX(m.kickoff_utc) AS last_played_utc, ANY_VALUE(p.player_name) AS pname
                FROM fact_player_match p
                JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
                WHERE p.team_id = ? AND p.minutes_played > 0
                GROUP BY p.player_id
                """,
                [tid],
            ).fetchall()

        last_played_map: Dict[int, datetime] = {}
        name_to_pid: Dict[str, int] = {}
        pid_to_name: Dict[int, str] = {}
        for r in played_rows:
            pid = int(r[0])
            dt = r[1].to_pydatetime() if isinstance(r[1], pd.Timestamp) else r[1]
            if dt is not None and dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            if dt is not None:
                last_played_map[pid] = dt
            pname = str(r[2] or "")
            if pname:
                pid_to_name[pid] = pname
                name_to_pid[_norm_player_name(pname)] = pid

        # Also add players from dim_players_master for name matching (covers injured squad members with 0 mins)
        try:
            mp_rows = self.conn.execute(
                "SELECT player_id, player_name FROM dim_players_master WHERE latest_team_id = ?",
                [tid],
            ).fetchall()
            for r in mp_rows:
                pid = int(r[0])
                pname = str(r[1] or "")
                if pid > 0 and pname:
                    pid_to_name.setdefault(pid, pname)
                    name_to_pid.setdefault(_norm_player_name(pname), pid)
        except Exception:
            pass

        result: Dict[int, Dict[str, Any]] = {}

        def _merge_entry(
            pid: int,
            pname: str,
            status: AvailabilityStatus,
            unavail_type: str,
            expected_return: str,
            expected_return_date: str,
            source: str,
            reason_detail: str,
            as_of_dt: Optional[datetime],
            priority: int,
        ) -> None:
            if pid <= 0:
                return
            existing = result.get(pid)
            if existing is None:
                result[pid] = {
                    "player_id": pid,
                    "player_name": pname or pid_to_name.get(pid, f"player_{pid}"),
                    "status": status.value,
                    "is_hard_excluded": bool(status.is_hard_excluded),
                    "unavail_type": unavail_type,
                    "expected_return": expected_return or "",
                    "expected_return_date": expected_return_date or "",
                    "sources": [source],
                    "reason_detail": reason_detail or "",
                    "as_of_utc": as_of_dt.isoformat() if isinstance(as_of_dt, datetime) else "",
                    "_priority": priority,
                }
            else:
                if source not in existing["sources"]:
                    existing["sources"].append(source)
                if priority < existing["_priority"]:
                    existing["status"] = status.value
                    existing["is_hard_excluded"] = bool(status.is_hard_excluded)
                    existing["unavail_type"] = unavail_type or existing["unavail_type"]
                    existing["_priority"] = priority
                if expected_return and not existing["expected_return"]:
                    existing["expected_return"] = expected_return
                if expected_return_date and not existing["expected_return_date"]:
                    existing["expected_return_date"] = expected_return_date
                if reason_detail and reason_detail not in existing["reason_detail"]:
                    existing["reason_detail"] = (
                        f"{existing['reason_detail']}; {reason_detail}".strip("; ")
                    )

        def _classify_unavail_type(utype: str, exp_ret: str = "", reason: str = "") -> AvailabilityStatus:
            u = str(utype or "").lower().strip()
            if "susp" in u or "red" in u or "ban" in u:
                return AvailabilityStatus.UNAVAILABLE_SUSPENDED
            if "inter" in u or "national" in u or "olymp" in u:
                return AvailabilityStatus.UNAVAILABLE_INTERNATIONAL
            return AvailabilityStatus.UNAVAILABLE_INJURED

        # Source 1: Live squad availability (FotMob squad.squad + lastLineupStats.unavailable)
        if include_live_squad:
            sq_df = self.get_squad_availability(tid)
            if not sq_df.empty:
                for _, r in sq_df.iterrows():
                    as_of = r.get("as_of_utc")
                    if isinstance(as_of, pd.Timestamp):
                        as_of = as_of.to_pydatetime()
                    if isinstance(as_of, datetime) and as_of.tzinfo is not None:
                        as_of = as_of.replace(tzinfo=None)
                    if cut is not None and isinstance(as_of, datetime) and as_of > cut:
                        continue
                    pid = int(r["player_id"])
                    pname = str(r.get("player_name") or "")
                    utype = str(r.get("unavail_type") or "injury")
                    exp_ret = str(r.get("expected_return") or "")
                    exp_ret_dt = str(r.get("expected_return_date") or "")
                    src = str(r.get("source") or "fotmob_squad")
                    status_code = str(r.get("status_code") or "")
                    # Skip expired suspensions if expected_return_date is strictly before ref_utc
                    if exp_ret_dt and effective_ref is not None and "susp" in utype.lower():
                        try:
                            erd = datetime.fromisoformat(exp_ret_dt.replace("Z", "+00:00")).replace(tzinfo=None)
                            if erd < effective_ref:
                                continue
                        except Exception:
                            pass
                    try:
                        st = AvailabilityStatus(status_code) if status_code else _classify_unavail_type(utype, exp_ret)
                    except ValueError:
                        st = _classify_unavail_type(utype, exp_ret)
                    prio = 1 if src == "fotmob_squad" else 2
                    _merge_entry(
                        pid=pid,
                        pname=pname,
                        status=st,
                        unavail_type=utype,
                        expected_return=exp_ret,
                        expected_return_date=exp_ret_dt,
                        source=src,
                        reason_detail=str(r.get("reason_detail") or exp_ret or utype),
                        as_of_dt=as_of if isinstance(as_of, datetime) else None,
                        priority=prio,
                    )

        # Source 2: Recent in-match injury sub-outs (strictly causal: kickoff_utc < cut)
        if effective_ref is not None:
            sub_lookback = effective_ref - timedelta(days=14)
            if cut is not None:
                inj_sub_df = self.conn.execute(
                    f"""
                    SELECT p.player_id, p.player_name, p.sub_off_min, m.match_id, m.kickoff_utc, m.opponent_name
                    FROM fact_player_match p
                    JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
                    WHERE p.team_id = ? AND p.injured_sub_out = TRUE
                      AND m.kickoff_utc >= ? AND m.kickoff_utc < ?
                    ORDER BY m.kickoff_utc DESC
                    """,
                    [tid, sub_lookback, cut],
                ).df()
            else:
                inj_sub_df = self.conn.execute(
                    f"""
                    SELECT p.player_id, p.player_name, p.sub_off_min, m.match_id, m.kickoff_utc, m.opponent_name
                    FROM fact_player_match p
                    JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
                    WHERE p.team_id = ? AND p.injured_sub_out = TRUE
                      AND m.kickoff_utc >= ?
                    ORDER BY m.kickoff_utc DESC
                    """,
                    [tid, sub_lookback],
                ).df()
            if not inj_sub_df.empty:
                for _, r in inj_sub_df.iterrows():
                    pid = int(r["player_id"])
                    ko = r["kickoff_utc"]
                    if isinstance(ko, pd.Timestamp):
                        ko = ko.to_pydatetime()
                    if isinstance(ko, datetime) and ko.tzinfo is not None:
                        ko = ko.replace(tzinfo=None)
                    # If the player already played a subsequent match after the injury sub-out, they recovered!
                    lp = last_played_map.get(pid)
                    if lp is not None and isinstance(ko, datetime) and lp > ko:
                        continue
                    sub_min = int(r["sub_off_min"]) if pd.notna(r.get("sub_off_min")) else 0
                    opp_nm = str(r.get("opponent_name") or "")
                    _merge_entry(
                        pid=pid,
                        pname=str(r.get("player_name") or ""),
                        status=AvailabilityStatus.DOUBTFUL_INJURY_SUB,
                        unavail_type="injury_sub_out",
                        expected_return="",
                        expected_return_date="",
                        source="match_injured_sub_out",
                        reason_detail=f"injured_sub_out vs {opp_nm} @{sub_min}m",
                        as_of_dt=ko if isinstance(ko, datetime) else None,
                        priority=2,
                    )

        # Source 3: Latest match unavailable list (strictly causal)
        if latest_match_id is not None:
            unav_df = self.get_match_unavailable(latest_match_id, team_id=tid)
            if not unav_df.empty:
                for _, r in unav_df.iterrows():
                    pid = int(r["player_id"])
                    lp = last_played_map.get(pid)
                    if lp is not None and latest_ko is not None and lp > latest_ko:
                        continue
                    utype = str(r.get("unavail_type") or "injury")
                    exp_ret = str(r.get("expected_return") or "")
                    # For match-level suspension, usually 1-match ban unless live squad confirms ongoing
                    if "susp" in utype.lower() and include_live_squad and pid not in result:
                        continue
                    st = _classify_unavail_type(utype, exp_ret)
                    _merge_entry(
                        pid=pid,
                        pname=str(r.get("player_name") or ""),
                        status=st,
                        unavail_type=utype,
                        expected_return=exp_ret,
                        expected_return_date="",
                        source="latest_match_unavailable",
                        reason_detail=exp_ret or utype,
                        as_of_dt=latest_ko,
                        priority=3,
                    )

        # Source 4: Transfermarkt injuries meta (name-matched, live only, club-isolated)
        if include_live_squad:
            try:
                if tm_club_id is not None and int(tm_club_id) > 0:
                    tm_df = self.conn.execute(
                        "SELECT * FROM fact_injuries_meta WHERE club_id = ?",
                        [int(tm_club_id)],
                    ).df()
                else:
                    tm_df = self.conn.execute("SELECT * FROM fact_injuries_meta").df()
            except Exception:
                tm_df = pd.DataFrame()
            if not tm_df.empty and name_to_pid:
                # If multi-club TM rows exist without explicit tm_club_id, keep only the club matching >=1 exact roster player
                if (tm_club_id is None or int(tm_club_id) <= 0) and "club_id" in tm_df.columns:
                    club_ids_present = [int(c) for c in tm_df["club_id"].dropna().unique().tolist()]
                    if len(club_ids_present) > 1:
                        best_cid = None
                        best_hits = 0
                        for cid_cand in club_ids_present:
                            sub_c = tm_df[tm_df["club_id"] == cid_cand]
                            hits = sum(
                                1 for _, rr in sub_c.iterrows()
                                if _norm_player_name(str(rr.get("player_name_norm") or rr.get("player_name") or "")) in name_to_pid
                            )
                            if hits > best_hits:
                                best_hits = hits
                                best_cid = cid_cand
                        tm_df = tm_df[tm_df["club_id"] == best_cid] if (best_cid is not None and best_hits > 0) else pd.DataFrame()
                for _, r in tm_df.iterrows():
                    tm_name = str(r.get("player_name_norm") or r.get("player_name") or "").strip()
                    if not tm_name:
                        continue
                    cur_inj = str(r.get("current_injury") or r.get("injury_type") or "").strip()
                    if not cur_inj or cur_inj.lower() in ("none", "fit", "healthy", "-", "n/a", "null"):
                        continue
                    norm_tm = _norm_player_name(tm_name)
                    matched_pid = name_to_pid.get(norm_tm)
                    if matched_pid is None and len(norm_tm.split()) >= 1:
                        last_tok = norm_tm.split()[-1]
                        cands = [p for n, p in name_to_pid.items() if n.endswith(f" {last_tok}") or n == last_tok]
                        if len(cands) == 1:
                            matched_pid = cands[0]
                    if matched_pid is None:
                        continue
                    upd = r.get("updated_utc")
                    if isinstance(upd, pd.Timestamp):
                        upd = upd.to_pydatetime()
                    if isinstance(upd, datetime) and upd.tzinfo is not None:
                        upd = upd.replace(tzinfo=None)
                    if cut is not None and isinstance(upd, datetime) and upd > cut:
                        continue
                    lp = last_played_map.get(matched_pid)
                    if lp is not None and isinstance(upd, datetime) and lp > upd:
                        continue
                    ret_dt = str(r.get("expected_return") or "")
                    _merge_entry(
                        pid=matched_pid,
                        pname=pid_to_name.get(matched_pid, tm_name),
                        status=AvailabilityStatus.UNAVAILABLE_INJURED,
                        unavail_type="injury",
                        expected_return=ret_dt,
                        expected_return_date="",
                        source="transfermarkt",
                        reason_detail=cur_inj,
                        as_of_dt=upd if isinstance(upd, datetime) else None,
                        priority=3,
                    )

        # Strip internal priority helper key
        for v in result.values():
            v.pop("_priority", None)
        return result

    def get_team_matches_and_unavailable_before(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Return strictly causal `(team_matches_df, unavail_df)` with `competition_id`, `competition`,
        and `kickoff_utc` for unbiased competition-tier start affinity computation (zero SQL in engines).
        """
        tid = int(team_id)
        has_primary = self.conn.execute(
            "SELECT COUNT(*) FROM fact_matches_all_comps WHERE team_id = ?",
            [tid],
        ).fetchone()[0] > 0
        tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            m_df = self.conn.execute(
                f"""
                SELECT match_id, team_id, kickoff_utc,
                       COALESCE(competition_id, 0) AS competition_id,
                       COALESCE(competition, '') AS competition,
                       opponent_id, opponent_name, is_home
                FROM {tbl}
                WHERE team_id = ? AND kickoff_utc < ?
                ORDER BY kickoff_utc ASC, match_id ASC
                """,
                [tid, cut],
            ).df()
        else:
            m_df = self.conn.execute(
                f"""
                SELECT match_id, team_id, kickoff_utc,
                       COALESCE(competition_id, 0) AS competition_id,
                       COALESCE(competition, '') AS competition,
                       opponent_id, opponent_name, is_home
                FROM {tbl}
                WHERE team_id = ?
                ORDER BY kickoff_utc ASC, match_id ASC
                """,
                [tid],
            ).df()
        if m_df.empty:
            return m_df, pd.DataFrame()
        m_ids = [int(x) for x in m_df["match_id"].dropna().unique().tolist()]
        u_df = self.conn.execute(
            "SELECT match_id, team_id, player_id, unavail_type FROM fact_player_unavailable WHERE team_id = ?",
            [tid],
        ).df()
        if not u_df.empty:
            u_df = u_df[u_df["match_id"].isin(m_ids)].copy()
        return m_df, u_df

    def canonicalize_player_names(self) -> Dict[str, int]:
        """
        PK-safe, idempotent write-time canonicalization of `player_name` per `player_id` across
        `dim_players_master`, `fact_player_match`, `fact_player_unavailable`, `fact_squad_availability`,
        and `fact_shot_events`.

        Resolution priority per `player_id`:
          1) Official FotMob squad roster name in `dim_players_master` (rows with squad metadata populated)
          2) Statistical mode of NFC-normalized non-empty names in `fact_player_match`
             (tie-broken by latest `kickoff_utc`, then diacritic richness)
          3) Fallback from `dim_players_master` / `fact_squad_availability` / `fact_player_unavailable`

        Guarantees that read-only V2.1 `engine2_fatigue.py` (which executes `GROUP BY player_name`)
        never splits a single `player_id` across accent/encoding variants.
        """
        def _nfc(val: Any) -> str:
            s = unicodedata.normalize("NFC", str(val or "")).strip()
            return " ".join(s.split()) if s else ""

        def _non_ascii_count(s: str) -> int:
            return sum(1 for ch in s if ord(ch) > 127)

        canon: Dict[int, str] = {}

        # Priority 1: Official FotMob squad roster entries in dim_players_master
        try:
            dm_rows = self.conn.execute(
                """
                SELECT player_id, player_name, position_ids_desc, date_of_birth, shirt_number
                FROM dim_players_master
                WHERE player_id > 0 AND COALESCE(player_name, '') != ''
                """
            ).fetchall()
        except Exception:
            dm_rows = []

        fallback_master: Dict[int, str] = {}
        for r in dm_rows:
            pid = int(r[0])
            nm = _nfc(r[1])
            if not nm:
                continue
            has_squad_meta = bool(str(r[2] or "").strip() or str(r[3] or "").strip() or str(r[4] or "").strip())
            if has_squad_meta:
                canon[pid] = nm
            else:
                fallback_master[pid] = nm

        # Priority 2: Statistical mode across fact_player_match (tie-broken by latest kickoff_utc, then diacritic count)
        try:
            pm_rows = self.conn.execute(
                """
                WITH m_ko AS (
                    SELECT match_id, team_id, kickoff_utc FROM fact_matches_all_comps
                    UNION ALL
                    SELECT match_id, team_id, kickoff_utc FROM fact_team_match_context
                ),
                m_ko_dedup AS (
                    SELECT match_id, team_id, MAX(kickoff_utc) AS kickoff_utc
                    FROM m_ko
                    GROUP BY match_id, team_id
                )
                SELECT p.player_id, p.player_name, COUNT(*) AS cnt,
                       MAX(COALESCE(m.kickoff_utc, TIMESTAMP '1970-01-01')) AS max_ko
                FROM fact_player_match p
                LEFT JOIN m_ko_dedup m ON p.match_id = m.match_id AND p.team_id = m.team_id
                WHERE p.player_id > 0 AND COALESCE(p.player_name, '') != ''
                GROUP BY p.player_id, p.player_name
                """
            ).fetchall()
        except Exception:
            pm_rows = []

        # Aggregate NFC-equivalent variants per player_id
        by_pid: Dict[int, Dict[str, Tuple[int, Any]]] = {}
        for r in pm_rows:
            pid = int(r[0])
            nm = _nfc(r[1])
            if not nm:
                continue
            cnt = int(r[2] or 0)
            mko = r[3]
            slot = by_pid.setdefault(pid, {})
            if nm in slot:
                prev_cnt, prev_ko = slot[nm]
                best_ko = mko if (prev_ko is None or (mko is not None and mko > prev_ko)) else prev_ko
                slot[nm] = (prev_cnt + cnt, best_ko)
            else:
                slot[nm] = (cnt, mko)

        for pid, variants in by_pid.items():
            if pid in canon:
                continue
            best_nm = max(
                variants.items(),
                key=lambda kv: (
                    kv[1][0],
                    str(kv[1][1] or ""),
                    _non_ascii_count(kv[0]),
                    len(kv[0]),
                ),
            )[0]
            canon[pid] = best_nm

        # Priority 3: Fallback master / squad_availability / unavailable names
        for pid, nm in fallback_master.items():
            canon.setdefault(pid, nm)

        for tbl_fb in ("fact_squad_availability", "fact_player_unavailable"):
            try:
                fb_rows = self.conn.execute(
                    f"SELECT DISTINCT player_id, player_name FROM {tbl_fb} WHERE player_id > 0 AND COALESCE(player_name, '') != ''"
                ).fetchall()
                for r in fb_rows:
                    pid = int(r[0])
                    nm = _nfc(r[1])
                    if pid > 0 and nm:
                        canon.setdefault(pid, nm)
            except Exception:
                continue

        if not canon:
            return {"canonical_players": 0, "tables_updated": 0}

        canon_df = pd.DataFrame(
            [{"player_id": int(pid), "canon_name": nm} for pid, nm in canon.items()]
        )
        self.conn.register("_v51_canon_player_names", canon_df)
        updated_tables = 0
        try:
            for tbl_upd in (
                "dim_players_master",
                "fact_player_match",
                "fact_player_unavailable",
                "fact_squad_availability",
                "fact_shot_events",
            ):
                try:
                    self.conn.execute(
                        f"""
                        UPDATE {tbl_upd} AS t
                        SET player_name = c.canon_name
                        FROM _v51_canon_player_names AS c
                        WHERE t.player_id = c.player_id
                          AND COALESCE(t.player_name, '') != c.canon_name
                        """
                    )
                    updated_tables += 1
                except Exception:
                    continue
        finally:
            try:
                self.conn.unregister("_v51_canon_player_names")
            except Exception:
                pass
        return {"canonical_players": len(canon), "tables_updated": updated_tables}

    def find_split_player_names(self, team_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Return any `player_id` that maps to >1 distinct non-empty `player_name` across
        `fact_player_match` / `dim_players_master` / `fact_squad_availability` / `fact_player_unavailable`.
        Used by Gate 16 (`PLAYER_ID_CANONICAL_NAME_UNIQUE`) without raw SQL in the app layer.
        """
        cond_t = "AND team_id = ?" if team_id is not None else ""
        cond_dm = "AND latest_team_id = ?" if team_id is not None else ""
        params: List[Any] = [int(team_id)] * 4 if team_id is not None else []
        df = self.conn.execute(
            f"""
            WITH all_names AS (
                SELECT player_id, player_name FROM fact_player_match WHERE player_id > 0 AND COALESCE(player_name, '') != '' {cond_t}
                UNION
                SELECT player_id, player_name FROM dim_players_master WHERE player_id > 0 AND COALESCE(player_name, '') != '' {cond_dm}
                UNION
                SELECT player_id, player_name FROM fact_squad_availability WHERE player_id > 0 AND COALESCE(player_name, '') != '' {cond_t}
                UNION
                SELECT player_id, player_name FROM fact_player_unavailable WHERE player_id > 0 AND COALESCE(player_name, '') != '' {cond_t}
            )
            SELECT player_id, LIST(DISTINCT player_name ORDER BY player_name) AS names, COUNT(DISTINCT player_name) AS n_names
            FROM all_names
            GROUP BY player_id
            HAVING COUNT(DISTINCT player_name) > 1
            ORDER BY player_id ASC
            """,
            params,
        ).df()
        if df.empty:
            return []
        return [
            {
                "player_id": int(r["player_id"]),
                "names": list(r["names"]),
                "count": int(r["n_names"]),
            }
            for _, r in df.iterrows()
        ]

    def find_invalid_optical_distance_rows(self, max_km: float = 22.0) -> List[Dict[str, Any]]:
        """
        Return any `fact_player_match` rows whose `distance_km` violates physical bounds:
        must be NULL or strictly within (0, max_km] km, and never non-NULL when minutes_played <= 0.
        Used by Gate 21 (`DUAL_CHANNEL_EFFORT_UNIT_GK_EXEMPT_AND_IFAB_GATE`) without raw SQL in app layer.
        """
        df = self.conn.execute(
            """
            SELECT match_id, player_id, player_name, COALESCE(minutes_played, 0) AS minutes_played, distance_km
            FROM fact_player_match
            WHERE distance_km IS NOT NULL
              AND (
                  distance_km < 0.0
                  OR distance_km > ?
                  OR (distance_km > 0.0 AND COALESCE(minutes_played, 0) <= 0)
                  OR (COALESCE(tracking_available, FALSE) = TRUE AND distance_km <= 0.0)
              )
            ORDER BY match_id DESC, player_id ASC
            LIMIT 50
            """,
            [float(max_km)],
        ).df()
        if df.empty:
            return []
        return [
            {
                "match_id": int(r["match_id"]),
                "player_id": int(r["player_id"]),
                "player_name": str(r["player_name"] or ""),
                "minutes_played": int(r["minutes_played"]),
                "distance_km": float(r["distance_km"]),
            }
            for _, r in df.iterrows()
        ]


class BaselineRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def get_all_df(self) -> pd.DataFrame:
        return self.conn.execute("SELECT * FROM dim_opponent_baselines").df()

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM dim_opponent_baselines").fetchone()[0])

    def get_opponent_map(self) -> Dict[int, Dict[str, Any]]:
        df_opp = self.get_all_df()
        if df_opp.empty:
            return {}
        return {
            int(r["team_id"]): {
                "team_name": str(r["team_name"]),
                "matches_played": int(r["matches_played"]),
                "xg_for": float(r["smoothed_xg_for_pm"]),
                "xg_against": float(r["smoothed_xg_against_pm"]),
            }
            for _, r in df_opp.iterrows()
        }

    def upsert_baselines(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "dim_opponent_baselines", rows)


class InjuryRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def get_all_df(self) -> pd.DataFrame:
        return self.conn.execute("SELECT * FROM fact_injuries_meta").df()

    def upsert_injuries(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_injuries_meta", rows)


class TacticalMetaRepository:
    """Causal repository for coach, formation, attacking zones (H1/H2), and substitution logs."""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def upsert_tactical_meta(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_match_tactical_meta", rows)

    def upsert_substitutions(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_match_substitutions", rows)

    def count_team_tactical_meta(self, team_id: int) -> int:
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM fact_match_tactical_meta WHERE team_id = ?",
                [int(team_id)],
            ).fetchone()[0]
        )

    def get_team_tactical_meta(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        where = "WHERE team_id = ?"
        params: List[Any] = [int(team_id)]
        if before_utc is not None:
            where += " AND kickoff_utc < ?"
            params.append(before_utc.replace(tzinfo=None))
        lim_sql = f" LIMIT {int(limit)}" if limit is not None else ""
        return self.conn.execute(
            f"""
            SELECT * FROM fact_match_tactical_meta
            {where}
            ORDER BY kickoff_utc DESC
            {lim_sql}
            """,
            params,
        ).df()

    def get_all_tactical_meta(self, before_utc: Optional[datetime] = None) -> pd.DataFrame:
        """Bulk fetch tactical metadata ordered chronologically ASC (avoids N+1 queries and DESC-order bugs)."""
        if before_utc is not None:
            return self.conn.execute(
                "SELECT * FROM fact_match_tactical_meta WHERE kickoff_utc < ? ORDER BY kickoff_utc ASC, match_id ASC, team_id ASC",
                [before_utc.replace(tzinfo=None)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_match_tactical_meta ORDER BY kickoff_utc ASC, match_id ASC, team_id ASC"
        ).df()

    def get_match_tactical_meta(self, match_id: int, team_id: Optional[int] = None) -> pd.DataFrame:
        if team_id is not None:
            return self.conn.execute(
                "SELECT * FROM fact_match_tactical_meta WHERE match_id = ? AND team_id = ?",
                [int(match_id), int(team_id)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_match_tactical_meta WHERE match_id = ?",
            [int(match_id)],
        ).df()

    def get_team_substitutions(
        self,
        team_id: int,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        where = "WHERE team_id = ?"
        params: List[Any] = [int(team_id)]
        if before_utc is not None:
            where += " AND kickoff_utc < ?"
            params.append(before_utc.replace(tzinfo=None))
        return self.conn.execute(
            f"""
            SELECT * FROM fact_match_substitutions
            {where}
            ORDER BY kickoff_utc ASC, sub_seq ASC
            """,
            params,
        ).df()

    def get_match_substitutions(self, match_id: int, team_id: Optional[int] = None) -> pd.DataFrame:
        if team_id is not None:
            return self.conn.execute(
                "SELECT * FROM fact_match_substitutions WHERE match_id = ? AND team_id = ? ORDER BY sub_seq ASC",
                [int(match_id), int(team_id)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_match_substitutions WHERE match_id = ? ORDER BY team_id ASC, sub_seq ASC",
            [int(match_id)],
        ).df()


class EnvironmentRepository:
    """Causal repository for multi-competition standings snapshots/history and 7-day look-ahead schedules."""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def upsert_standings(self, rows: Sequence[Dict[str, Any]]) -> int:
        n = upsert_many(self.conn, "fact_standings_snapshot", rows)
        if rows:
            hist_rows = []
            for r in rows:
                as_of = r.get("snapshot_as_of_utc")
                if isinstance(as_of, datetime):
                    sdate = as_of.strftime("%Y-%m-%d")
                elif as_of:
                    sdate = str(as_of)[:10]
                else:
                    sdate = "unknown"
                hr = dict(r)
                hr["snapshot_date"] = sdate
                hist_rows.append(hr)
            upsert_many(self.conn, "fact_standings_history", hist_rows)
        return n

    def upsert_schedule_horizon(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_schedule_horizon", rows)

    def count_team_standings(self, team_id: int) -> int:
        return int(
            self.conn.execute(
                "SELECT COUNT(*) FROM fact_standings_snapshot WHERE team_id = ?",
                [int(team_id)],
            ).fetchone()[0]
        )

    def get_team_standings(
        self,
        team_id: int,
        cutoff_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Return standings rows for `team_id` strictly honoring causal cutoff:
        when `cutoff_utc` is given, prefers latest `fact_standings_history` per competition <= cutoff_utc,
        falling back to `fact_standings_snapshot`.
        """
        tid = int(team_id)
        if cutoff_utc is not None:
            cut = cutoff_utc.replace(tzinfo=None)
            hist_df = self.conn.execute(
                """
                WITH ranked AS (
                    SELECT *,
                           ROW_NUMBER() OVER (PARTITION BY competition_id ORDER BY snapshot_as_of_utc DESC, snapshot_date DESC) AS rn
                    FROM fact_standings_history
                    WHERE team_id = ? AND snapshot_as_of_utc IS NOT NULL AND snapshot_as_of_utc <= ?
                )
                SELECT competition_id, team_id, team_name, competition_name, rank_idx, total_teams,
                       played, wins, draws, losses, pts, goal_diff,
                       pts_to_top1, pts_to_top4, pts_to_top8, pts_to_playoff_cut, pts_to_relegation,
                       snapshot_as_of_utc
                FROM ranked
                WHERE rn = 1
                ORDER BY competition_id ASC
                """,
                [tid, cut],
            ).df()
            if not hist_df.empty:
                return hist_df

        where = "WHERE team_id = ?"
        params: list[Any] = [tid]
        if cutoff_utc is not None:
            where += " AND snapshot_as_of_utc IS NOT NULL AND snapshot_as_of_utc <= ?"
            params.append(cutoff_utc.replace(tzinfo=None))
        return self.conn.execute(
            f"SELECT * FROM fact_standings_snapshot {where} ORDER BY competition_id ASC",
            params,
        ).df()

    def get_competition_standings(
        self,
        competition_id: int,
        cutoff_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        where = "WHERE competition_id = ?"
        params: list[Any] = [int(competition_id)]
        if cutoff_utc is not None:
            where += " AND snapshot_as_of_utc IS NOT NULL AND snapshot_as_of_utc <= ?"
            params.append(cutoff_utc.replace(tzinfo=None))
        return self.conn.execute(
            f"SELECT * FROM fact_standings_snapshot {where} ORDER BY rank_idx ASC",
            params,
        ).df()

    def get_lookahead_fixtures(
        self,
        team_id: int,
        target_kickoff_utc: datetime,
        target_match_id: Optional[int] = None,
        horizon_days: int = 7,
    ) -> pd.DataFrame:
        """
        Strictly fetch scheduled competitive fixtures AFTER `target_kickoff_utc` within `horizon_days`:
          kickoff_utc > target_kickoff_utc AND match_id != target_match_id AND competition_id != 489 (Friendlies).
        Does NOT filter on `finished` so historical pre-match reviews see the true known schedule ahead.
        """
        from datetime import timedelta

        t_ko = target_kickoff_utc.replace(tzinfo=None)
        t_end = t_ko + timedelta(days=int(horizon_days))
        excl_mid = int(target_match_id) if target_match_id is not None else -1
        return self.conn.execute(
            """
            SELECT * FROM fact_schedule_horizon
            WHERE team_id = ?
              AND kickoff_utc > ?
              AND kickoff_utc <= ?
              AND match_id != ?
              AND competition_id != 489
              AND LOWER(COALESCE(competition_name, '')) NOT LIKE '%friendl%'
            ORDER BY kickoff_utc ASC
            """,
            [int(team_id), t_ko, t_end, excl_mid],
        ).df()

    def get_match_competition_id(self, team_id: int, match_id: int) -> int:
        row = self.conn.execute(
            "SELECT competition_id FROM fact_schedule_horizon WHERE team_id = ? AND match_id = ? LIMIT 1",
            [int(team_id), int(match_id)],
        ).fetchone()
        return int(row[0]) if row and row[0] is not None else 0

    def find_scheduled_fixture_vs_opponent(
        self,
        team_id: int,
        *,
        opponent_id: Optional[int] = None,
        opponent_name: Optional[str] = None,
        after_utc: Optional[datetime] = None,
    ) -> Optional[Dict[str, Any]]:
        """Find nearest scheduled competitive fixture vs a specific opponent from fact_schedule_horizon."""
        params: list[Any] = [int(team_id)]
        where = (
            "WHERE team_id = ? AND competition_id != 489 "
            "AND LOWER(COALESCE(competition_name, '')) NOT LIKE '%friendl%'"
        )
        if after_utc is not None:
            where += " AND kickoff_utc >= ?"
            params.append(after_utc.replace(tzinfo=None))
        if opponent_id is not None:
            where += " AND opponent_id = ?"
            params.append(int(opponent_id))
        elif opponent_name:
            where += " AND LOWER(COALESCE(opponent_name, '')) LIKE ?"
            params.append(f"%{str(opponent_name).strip().lower()}%")
        else:
            return None
        df = self.conn.execute(
            f"""
            SELECT match_id, competition_id, competition_name, opponent_id, opponent_name, kickoff_utc, is_home
            FROM fact_schedule_horizon
            {where}
            ORDER BY kickoff_utc ASC
            LIMIT 1
            """,
            params,
        ).df()
        if df.empty:
            return None
        r = df.iloc[0]
        ko = None
        if r.get("kickoff_utc") is not None and pd.notna(r.get("kickoff_utc")):
            try:
                ko = pd.to_datetime(r["kickoff_utc"]).to_pydatetime().replace(tzinfo=None)
            except Exception:
                ko = None
        return {
            "match_id": int(r["match_id"]) if pd.notna(r.get("match_id")) else None,
            "competition_id": int(r["competition_id"]) if pd.notna(r.get("competition_id")) else None,
            "competition_name": str(r.get("competition_name") or ""),
            "opponent_id": int(r["opponent_id"]) if pd.notna(r.get("opponent_id")) else None,
            "opponent_name": str(r.get("opponent_name") or ""),
            "kickoff_utc": ko,
            "is_home": bool(r.get("is_home", True)),
        }

    def get_finished_schedule_match_ids(self, team_id: int) -> List[Dict[str, Any]]:
        """Return all finished official fixtures recorded in fact_schedule_horizon for `team_id`."""
        df = self.conn.execute(
            """
            SELECT match_id, competition_id, competition_name, opponent_id, opponent_name, kickoff_utc, is_home
            FROM fact_schedule_horizon
            WHERE team_id = ?
              AND finished = TRUE
              AND competition_id != 489
              AND LOWER(COALESCE(competition_name, '')) NOT LIKE '%friendl%'
            ORDER BY kickoff_utc ASC
            """,
            [int(team_id)],
        ).df()
        return df.to_dict("records") if not df.empty else []

    def get_schedule_horizon_team_ids(self) -> set[int]:
        rows = self.conn.execute("SELECT DISTINCT team_id FROM fact_schedule_horizon").fetchall()
        return {int(r[0]) for r in rows if r and r[0] is not None}

    def get_all_schedule_horizon(self, team_ids: Optional[Sequence[int]] = None) -> pd.DataFrame:
        if team_ids is not None:
            tids = sorted({int(t) for t in team_ids if t is not None})
            if not tids:
                return pd.DataFrame()
            placeholders = ",".join("?" for _ in tids)
            return self.conn.execute(
                f"""
                SELECT * FROM fact_schedule_horizon
                WHERE team_id IN ({placeholders})
                  AND competition_id != 489
                  AND LOWER(COALESCE(competition_name, '')) NOT LIKE '%friendl%'
                ORDER BY team_id ASC, kickoff_utc ASC, match_id ASC
                """,
                tids,
            ).df()
        return self.conn.execute(
            """
            SELECT * FROM fact_schedule_horizon
            WHERE competition_id != 489
              AND LOWER(COALESCE(competition_name, '')) NOT LIKE '%friendl%'
            ORDER BY team_id ASC, kickoff_utc ASC, match_id ASC
            """
        ).df()

    def upsert_league_splits(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_team_league_splits", rows)

    def get_team_league_splits(
        self,
        team_id: int,
        competition_id: Optional[int] = None,
    ) -> pd.DataFrame:
        if competition_id is not None and int(competition_id) > 0:
            return self.conn.execute(
                "SELECT * FROM fact_team_league_splits WHERE team_id = ? AND competition_id = ? ORDER BY split_type ASC",
                [int(team_id), int(competition_id)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_team_league_splits WHERE team_id = ? ORDER BY competition_id ASC, split_type ASC",
            [int(team_id)],
        ).df()

    def get_all_league_splits(self, competition_id: Optional[int] = None) -> pd.DataFrame:
        if competition_id is not None and int(competition_id) > 0:
            return self.conn.execute(
                "SELECT * FROM fact_team_league_splits WHERE competition_id = ? ORDER BY team_id ASC, split_type ASC",
                [int(competition_id)],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_team_league_splits ORDER BY competition_id ASC, team_id ASC, split_type ASC"
        ).df()

    def upsert_transfers_summary(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_team_transfers_summary", rows)

    def get_team_transfers_summary(self, team_id: int) -> Optional[Dict[str, Any]]:
        df = self.conn.execute(
            "SELECT * FROM fact_team_transfers_summary WHERE team_id = ? ORDER BY updated_utc DESC LIMIT 1",
            [int(team_id)],
        ).df()
        if df.empty:
            return None
        return df.iloc[0].to_dict()


class LakeRepository:
    """
    Long-term reusable cross-league / cross-season historical repository (V4.0/V5.0 Master Lakehouse).
    Persists players, coaches, coach tenure, teams, competitions, standings history, availability,
    half-stats, referee/venue, league splits, transfers, pre-match odds, and ingestion ledger.
    """

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def upsert_teams(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "dim_teams_master", rows)

    def upsert_competitions(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "dim_competitions_master", rows)

    def upsert_coach_tenures(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_coach_tenure_history", rows)

    def upsert_ingestion_records(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "meta_ingestion_registry", rows)

    def get_team_master(self, team_id: int) -> Optional[Dict[str, Any]]:
        df = self.conn.execute(
            "SELECT * FROM dim_teams_master WHERE team_id = ?",
            [int(team_id)],
        ).df()
        if df.empty:
            return None
        return df.iloc[0].to_dict()

    def get_all_teams_master(self) -> Dict[int, Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM dim_teams_master").df()
        if df.empty:
            return {}
        return {int(r["team_id"]): r.to_dict() for _, r in df.iterrows() if pd.notna(r.get("team_id"))}

    def get_all_competitions_master(self) -> List[Dict[str, Any]]:
        df = self.conn.execute("SELECT * FROM dim_competitions_master").df()
        if df.empty:
            return []
        return [r.to_dict() for _, r in df.iterrows()]

    def resolve_team_by_query(self, query: str) -> Optional[Dict[str, Any]]:
        q = str(query or "").strip().lower()
        if not q:
            return None
        df = self.conn.execute("SELECT * FROM dim_teams_master").df()
        if df.empty:
            return None
        for _, r in df.iterrows():
            names = [
                str(r.get("team_name") or "").lower(),
                str(r.get("short_name") or "").lower(),
                str(r.get("slug") or "").lower(),
            ]
            if q in names or any(q in n for n in names if n):
                return r.to_dict()
        return None

    def get_coach_tenure_summary(
        self,
        coach_id: int,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        if before_utc is not None:
            cut = before_utc.replace(tzinfo=None)
            return self.conn.execute(
                """
                SELECT * FROM fact_coach_tenure_history
                WHERE coach_id = ?
                  AND (COALESCE(source, 'match_derived') != 'match_derived'
                       OR (last_match_utc IS NOT NULL AND last_match_utc < ?))
                ORDER BY last_match_utc DESC
                """,
                [int(coach_id), cut],
            ).df()
        return self.conn.execute(
            "SELECT * FROM fact_coach_tenure_history WHERE coach_id = ? ORDER BY last_match_utc DESC",
            [int(coach_id)],
        ).df()

    def get_match_derived_coach_ids(self, team_id: int) -> set[int]:
        rows = self.conn.execute(
            "SELECT coach_id FROM fact_coach_tenure_history WHERE team_id = ? AND source = 'match_derived'",
            [int(team_id)],
        ).fetchall()
        return {int(r[0]) for r in rows if r and r[0] is not None}

    def get_ingested_match_ids(self, min_parser_version: Optional[str] = None) -> set[int]:
        if min_parser_version:
            rows = self.conn.execute(
                """
                SELECT CAST(entity_id AS BIGINT)
                FROM meta_ingestion_registry
                WHERE entity_type = 'match' AND parser_version >= ?
                """,
                [str(min_parser_version)],
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT CAST(entity_id AS BIGINT) FROM meta_ingestion_registry WHERE entity_type = 'match'"
            ).fetchall()
        ids = {int(r[0]) for r in rows if r and r[0] is not None}
        if not ids:
            fallback = self.conn.execute("SELECT DISTINCT match_id FROM fact_matches_all_comps").fetchall()
            ids = {int(r[0]) for r in fallback if r and r[0] is not None}
        return ids

    def refresh_master_dimensions_from_facts(self) -> Dict[str, int]:
        """
        Idempotently materialize long-term player, coach, coach-tenure, team, and competition
        master dimensions from all stored historical facts while preserving V5.0 enriched attributes.
        """
        from datetime import timezone

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        has_primary = int(self.conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps").fetchone()[0]) > 0
        ctx_tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"

        # 1. Players master dimension (preserving enriched V5.0 bio/position/value columns)
        self.conn.execute(
            f"""
            INSERT OR REPLACE INTO dim_players_master (
                player_id, player_name, latest_team_id, latest_position_line, latest_tactical_role,
                usual_pos_id, latest_age, first_seen_utc, last_seen_utc, total_matches_recorded,
                updated_utc, position_ids_desc, height_cm, date_of_birth, market_value_eur, shirt_number
            )
            WITH joined AS (
                SELECT p.player_id,
                       p.player_name,
                       p.team_id,
                       p.position_line,
                       p.tactical_role,
                       p.usual_pos_id,
                       p.age,
                       m.kickoff_utc,
                       ROW_NUMBER() OVER (PARTITION BY p.player_id ORDER BY m.kickoff_utc DESC, p.match_id DESC) AS rn
                FROM fact_player_match p
                JOIN {ctx_tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
                WHERE p.player_id > 0
            ),
            agg AS (
                SELECT player_id,
                       MIN(kickoff_utc) AS first_seen_utc,
                       MAX(kickoff_utc) AS last_seen_utc,
                       COUNT(DISTINCT match_id) AS total_matches_recorded
                FROM (
                    SELECT p.player_id, p.match_id, m.kickoff_utc
                    FROM fact_player_match p
                    JOIN {ctx_tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
                    WHERE p.player_id > 0 AND p.minutes_played > 0
                )
                GROUP BY player_id
            )
            SELECT j.player_id,
                   j.player_name,
                   j.team_id,
                   j.position_line,
                   j.tactical_role,
                   j.usual_pos_id,
                   CASE WHEN j.age > 0 THEN j.age ELSE COALESCE(prev.latest_age, 0) END,
                   COALESCE(a.first_seen_utc, j.kickoff_utc),
                   COALESCE(a.last_seen_utc, j.kickoff_utc),
                   COALESCE(a.total_matches_recorded, 0),
                   ?,
                   COALESCE(prev.position_ids_desc, ''),
                   COALESCE(prev.height_cm, 0),
                   COALESCE(prev.date_of_birth, ''),
                   COALESCE(prev.market_value_eur, 0),
                   COALESCE(prev.shirt_number, '')
            FROM joined j
            LEFT JOIN agg a ON j.player_id = a.player_id
            LEFT JOIN dim_players_master prev ON j.player_id = prev.player_id
            WHERE j.rn = 1
            """,
            [now_utc],
        )

        # 2. Coaches master dimension & cross-team tenure history
        self.conn.execute(
            """
            INSERT OR REPLACE INTO dim_coaches_master (
                coach_id, coach_name, latest_team_id, first_seen_utc, last_seen_utc,
                total_matches_recorded, updated_utc
            )
            WITH ranked AS (
                SELECT coach_id,
                       coach_name,
                       team_id,
                       kickoff_utc,
                       ROW_NUMBER() OVER (PARTITION BY coach_id ORDER BY kickoff_utc DESC, match_id DESC) AS rn
                FROM fact_match_tactical_meta
                WHERE coach_id > 0
            ),
            agg AS (
                SELECT coach_id,
                       MIN(kickoff_utc) AS first_seen_utc,
                       MAX(kickoff_utc) AS last_seen_utc,
                       COUNT(DISTINCT match_id) AS total_matches_recorded
                FROM fact_match_tactical_meta
                WHERE coach_id > 0
                GROUP BY coach_id
            )
            SELECT r.coach_id,
                   r.coach_name,
                   r.team_id,
                   a.first_seen_utc,
                   a.last_seen_utc,
                   a.total_matches_recorded,
                   ?
            FROM ranked r
            JOIN agg a ON r.coach_id = a.coach_id
            WHERE r.rn = 1
            """,
            [now_utc],
        )

        self.conn.execute(
            f"""
            INSERT OR REPLACE INTO fact_coach_tenure_history (
                coach_id, team_id, coach_name, first_match_utc, last_match_utc,
                matches_count, wins, draws, losses, points_per_game, season_tag, source
            )
            WITH calc AS (
                SELECT tm.coach_id,
                       tm.team_id,
                       ANY_VALUE(tm.coach_name) AS coach_name,
                       MIN(tm.kickoff_utc) AS first_match_utc,
                       MAX(tm.kickoff_utc) AS last_match_utc,
                       COUNT(DISTINCT tm.match_id) AS matches_count,
                       SUM(CASE WHEN mc.goals_for > mc.goals_against THEN 1 ELSE 0 END) AS wins,
                       SUM(CASE WHEN mc.goals_for = mc.goals_against THEN 1 ELSE 0 END) AS draws,
                       SUM(CASE WHEN mc.goals_for < mc.goals_against THEN 1 ELSE 0 END) AS losses
                FROM fact_match_tactical_meta tm
                LEFT JOIN {ctx_tbl} mc ON tm.match_id = mc.match_id AND tm.team_id = mc.team_id
                WHERE tm.coach_id > 0 AND tm.team_id > 0
                GROUP BY tm.coach_id, tm.team_id
            )
            SELECT c.coach_id,
                   c.team_id,
                   c.coach_name,
                   c.first_match_utc,
                   c.last_match_utc,
                   c.matches_count,
                   CAST(COALESCE(c.wins, prev.wins, 0) AS INT),
                   CAST(COALESCE(c.draws, prev.draws, 0) AS INT),
                   CAST(COALESCE(c.losses, prev.losses, 0) AS INT),
                   CASE WHEN c.matches_count > 0
                        THEN ROUND((3.0 * COALESCE(c.wins, 0) + COALESCE(c.draws, 0)) / c.matches_count, 2)
                        ELSE COALESCE(prev.points_per_game, 0.0) END,
                   COALESCE(prev.season_tag, ''),
                   'match_derived'
            FROM calc c
            LEFT JOIN fact_coach_tenure_history prev
              ON c.coach_id = prev.coach_id AND c.team_id = prev.team_id
            """
        )

        # 3. Competitions master dimension
        self.conn.execute(
            """
            INSERT OR REPLACE INTO dim_competitions_master (
                competition_id, competition_name, competition_tier, updated_utc
            )
            SELECT tm.competition_id,
                   ANY_VALUE(tm.competition_name) AS competition_name,
                   COALESCE(ANY_VALUE(prev.competition_tier), '') AS competition_tier,
                   ?
            FROM fact_match_tactical_meta tm
            LEFT JOIN dim_competitions_master prev ON tm.competition_id = prev.competition_id
            WHERE tm.competition_id > 0
            GROUP BY tm.competition_id
            """,
            [now_utc],
        )

        # 4. Teams master dimension (supplement from baselines while preserving V5.0 venue/GPS metadata)
        self.conn.execute(
            """
            INSERT OR REPLACE INTO dim_teams_master (
                team_id, team_name, short_name, slug, primary_league_id, primary_league_slug,
                updated_utc, stadium_name, stadium_lat, stadium_lon, stadium_surface,
                stadium_capacity, country_code
            )
            SELECT b.team_id,
                   b.team_name,
                   COALESCE(NULLIF(prev.short_name, ''), b.team_name),
                   COALESCE(NULLIF(prev.slug, ''), LOWER(REGEXP_REPLACE(b.team_name, '[^a-zA-Z0-9]+', '-', 'g'))),
                   CASE WHEN COALESCE(prev.primary_league_id, 0) > 0 THEN prev.primary_league_id ELSE COALESCE(b.league_id, 0) END,
                   COALESCE(prev.primary_league_slug, ''),
                   ?,
                   COALESCE(prev.stadium_name, ''),
                   COALESCE(prev.stadium_lat, 0.0),
                   COALESCE(prev.stadium_lon, 0.0),
                   COALESCE(prev.stadium_surface, ''),
                   COALESCE(prev.stadium_capacity, 0),
                   COALESCE(prev.country_code, '')
            FROM dim_opponent_baselines b
            LEFT JOIN dim_teams_master prev ON b.team_id = prev.team_id
            WHERE b.team_id > 0
            """,
            [now_utc],
        )

        return self.summary()

    def get_coach_career_history(
        self,
        coach_id: int,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch cross-team historical tactical matches for a coach (enables career-wide coach profiling)."""
        where = "WHERE coach_id = ?"
        params: list[Any] = [int(coach_id)]
        if before_utc is not None:
            where += " AND kickoff_utc < ?"
            params.append(before_utc.replace(tzinfo=None))
        return self.conn.execute(
            f"SELECT * FROM fact_match_tactical_meta {where} ORDER BY kickoff_utc DESC",
            params,
        ).df()

    def get_player_career_history(
        self,
        player_id: int,
        before_utc: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch cross-team, cross-season match history for a player from the long-term lake."""
        has_primary = int(self.conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps").fetchone()[0]) > 0
        ctx_tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        where = "WHERE p.player_id = ?"
        params: list[Any] = [int(player_id)]
        if before_utc is not None:
            where += " AND m.kickoff_utc < ?"
            params.append(before_utc.replace(tzinfo=None))
        return self.conn.execute(
            f"""
            SELECT p.*, m.kickoff_utc, m.opponent_id, m.opponent_name, m.competition, m.is_home, m.imputed_flag
            FROM fact_player_match p
            JOIN {ctx_tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
            {where}
            ORDER BY m.kickoff_utc ASC
            """,
            params,
        ).df()

    def summary(self) -> Dict[str, Any]:
        has_primary = int(self.conn.execute("SELECT COUNT(*) FROM fact_matches_all_comps").fetchone()[0]) > 0
        ctx_tbl = "fact_matches_all_comps" if has_primary else "fact_team_match_context"
        row = self.conn.execute(
            f"""
            SELECT COUNT(DISTINCT match_id),
                   COUNT(DISTINCT team_id),
                   MIN(kickoff_utc),
                   MAX(kickoff_utc)
            FROM {ctx_tbl}
            """
        ).fetchone()
        return {
            "unique_matches": int(row[0] or 0),
            "unique_teams": int(row[1] or 0),
            "min_kickoff_utc": row[2].isoformat() if row[2] is not None else None,
            "max_kickoff_utc": row[3].isoformat() if row[3] is not None else None,
            "players_master": int(self.conn.execute("SELECT COUNT(*) FROM dim_players_master").fetchone()[0]),
            "coaches_master": int(self.conn.execute("SELECT COUNT(*) FROM dim_coaches_master").fetchone()[0]),
            "coach_tenures": int(self.conn.execute("SELECT COUNT(*) FROM fact_coach_tenure_history").fetchone()[0]),
            "player_match_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE minutes_played > 0").fetchone()[0]),
            "shot_events": int(self.conn.execute("SELECT COUNT(*) FROM fact_shot_events").fetchone()[0]),
            "tactical_meta_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_match_tactical_meta").fetchone()[0]),
            "standings_history_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_standings_history").fetchone()[0]),
            "ingested_registry_rows": int(self.conn.execute("SELECT COUNT(*) FROM meta_ingestion_registry").fetchone()[0]),
            "squad_availability_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_squad_availability").fetchone()[0]),
            "half_stats_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_match_half_stats").fetchone()[0]),
            "referee_venue_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_match_referee_venue").fetchone()[0]),
            "league_splits_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_team_league_splits").fetchone()[0]),
            "transfers_summary_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_team_transfers_summary").fetchone()[0]),
            "pre_odds_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_match_pre_odds").fetchone()[0]),
            "timeline_event_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_match_timeline_events").fetchone()[0]),
            "optical_tracking_rows": int(self.conn.execute("SELECT COUNT(*) FROM fact_player_match WHERE COALESCE(tracking_available, FALSE) = TRUE").fetchone()[0]),
        }



class StorageFacade:
    """Unified repository access point around a DuckDB connection (zero raw SQL leakage into Engine/App)."""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn
        self.matches = MatchRepository(conn)
        self.players = PlayerRepository(conn)
        self.baselines = BaselineRepository(conn)
        self.injuries = InjuryRepository(conn)
        self.tactical = TacticalMetaRepository(conn)
        self.environment = EnvironmentRepository(conn)
        self.lake = LakeRepository(conn)

    def fingerprint(self, cutoff_utc: Optional[datetime] = None) -> str:
        return compute_db_fingerprint(self.conn, cutoff_utc=cutoff_utc)

    def get_max_kickoff_utc(self) -> Optional[datetime]:
        has_ctx = self.conn.execute("SELECT COUNT(*) FROM fact_team_match_context").fetchone()[0] > 0
        tbl = "fact_team_match_context" if has_ctx else "fact_matches_all_comps"
        max_ko = self.conn.execute(f"SELECT MAX(kickoff_utc) FROM {tbl}").fetchone()[0]
        if max_ko is None:
            return None
        if isinstance(max_ko, pd.Timestamp):
            max_ko = max_ko.to_pydatetime()
        return max_ko.replace(tzinfo=None)

