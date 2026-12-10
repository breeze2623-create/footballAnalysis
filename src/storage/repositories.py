from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional, Sequence, Tuple

import duckdb
import pandas as pd

from src.storage.duckdb_client import compute_db_fingerprint, upsert_many, upsert_row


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

    def get_all_valid_contexts(self, fallback_team_id: Optional[int] = None) -> pd.DataFrame:
        """Return all valid (imputed_flag=0) team-match contexts ordered chronologically (for corpus backtest)."""
        has_ctx = self.conn.execute("SELECT COUNT(*) FROM fact_team_match_context").fetchone()[0] > 0
        if has_ctx:
            return self.conn.execute(
                "SELECT * FROM fact_team_match_context WHERE imputed_flag = 0 ORDER BY kickoff_utc ASC"
            ).df()
        if fallback_team_id is not None:
            df = self.get_team_matches(int(fallback_team_id), ascending=True)
            return df[df["imputed_flag"] == 0].copy() if not df.empty else df
        return pd.DataFrame()


class PlayerRepository:
    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def get_team_appearances(self, team_id: int, only_played: bool = False) -> pd.DataFrame:
        extra = "AND minutes_played > 0" if only_played else ""
        return self.conn.execute(
            f"SELECT * FROM fact_player_match WHERE team_id = ? {extra}",
            [int(team_id)],
        ).df()

    def get_match_players(
        self,
        match_id: int,
        team_id: Optional[int] = None,
        only_played: bool = False,
    ) -> pd.DataFrame:
        conds = ["match_id = ?"]
        params: list[Any] = [int(match_id)]
        if team_id is not None:
            conds.append("team_id = ?")
            params.append(int(team_id))
        if only_played:
            conds.append("minutes_played > 0")
        where = " AND ".join(conds)
        return self.conn.execute(
            f"SELECT * FROM fact_player_match WHERE {where} ORDER BY is_starter DESC, minutes_played DESC, player_id ASC",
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
            SELECT p.*, m.kickoff_utc, m.opponent_name, m.competition, m.is_home, m.imputed_flag
            FROM fact_player_match p
            JOIN {tbl} m ON p.match_id = m.match_id AND p.team_id = m.team_id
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
                    SELECT match_id, team_id, kickoff_utc, opponent_name
                    FROM {tbl}
                    WHERE team_id = ? AND kickoff_utc < ?
                    ORDER BY kickoff_utc DESC
                    LIMIT ?
                )
                SELECT p.*, rm.kickoff_utc, rm.opponent_name
                FROM fact_player_match p
                JOIN recent_m rm ON p.match_id = rm.match_id AND p.team_id = rm.team_id
                ORDER BY rm.kickoff_utc ASC, p.is_starter DESC, p.minutes_played DESC
                """,
                [tid, cut, int(limit_matches)],
            ).df()
        return self.conn.execute(
            f"""
            WITH recent_m AS (
                SELECT match_id, team_id, kickoff_utc, opponent_name
                FROM {tbl}
                WHERE team_id = ?
                ORDER BY kickoff_utc DESC
                LIMIT ?
            )
            SELECT p.*, rm.kickoff_utc, rm.opponent_name
            FROM fact_player_match p
            JOIN recent_m rm ON p.match_id = rm.match_id AND p.team_id = rm.team_id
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
                SELECT match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc,
                       is_home, npxg_for, npxg_against, possession_pct, total_duels_density, is_extra_time,
                       red_card_mins_for, red_card_mins_against, total_mins, imputed_flag
                FROM fact_team_match_context
            """
        else:
            ctx_sql = """
                SELECT match_id, team_id, opponent_id, opponent_name, competition, kickoff_utc,
                       is_home, npxg_for, npxg_against, possession_pct, total_duels_density, is_extra_time,
                       red_card_mins_for, red_card_mins_against, total_mins, imputed_flag
                FROM fact_matches_all_comps
            """

        df = self.conn.execute(f"""
            WITH mctx AS ({ctx_sql})
            SELECT p.*,
                   m.opponent_id, m.opponent_name, m.competition, m.kickoff_utc, m.is_home,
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
    """Causal repository for multi-competition standings snapshots and 7-day look-ahead schedules."""

    def __init__(self, conn: duckdb.DuckDBPyConnection):
        self.conn = conn

    def upsert_standings(self, rows: Sequence[Dict[str, Any]]) -> int:
        return upsert_many(self.conn, "fact_standings_snapshot", rows)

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
        if `cutoff_utc` is given, ONLY rows with `snapshot_as_of_utc <= cutoff_utc` are returned.
        """
        where = "WHERE team_id = ?"
        params: List[Any] = [int(team_id)]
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
        params: List[Any] = [int(competition_id)]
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

