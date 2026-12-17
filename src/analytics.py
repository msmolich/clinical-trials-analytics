"""SQL query loading and analytics helpers for Clinical Trials Intelligence."""

from __future__ import annotations

import contextlib
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

DEFAULT_SQL_PATH = Path(__file__).resolve().parent.parent / "sql" / "analytics.sql"

_QUERY_MARKER_RE = re.compile(r"^\s*--\s*name:\s*([A-Za-z0-9_]+)\s*$")


@contextlib.contextmanager
def _open_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection and always close it to prevent Windows file locks."""
    resolved = Path(db_path)
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite database not found: {resolved}")

    conn = sqlite3.connect(str(resolved))
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
    finally:
        conn.close()


def _execute_rows(
    db_path: Path, sql: str, params: tuple[Any, ...] = ()
) -> List[Dict[str, Any]]:
    """Execute a read query and return rows as plain dictionaries."""
    with _open_connection(db_path) as conn:
        with contextlib.closing(conn.cursor()) as cur:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]


def load_named_queries(sql_path: Path = DEFAULT_SQL_PATH) -> Dict[str, str]:
    """Parse `-- name: <query_name>` blocks from a SQL file."""
    path = Path(sql_path)
    if not path.exists():
        raise FileNotFoundError(f"SQL file not found: {path}")

    queries: Dict[str, str] = {}
    current_name: Optional[str] = None
    buffer: List[str] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        match = _QUERY_MARKER_RE.match(line)
        if match:
            if current_name is not None:
                sql_body = "\n".join(buffer).strip()
                if sql_body:
                    queries[current_name] = sql_body
            current_name = match.group(1)
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name is not None:
        sql_body = "\n".join(buffer).strip()
        if sql_body:
            queries[current_name] = sql_body

    return queries


def run_query(
    db_path: Path,
    query_name: str,
    sql_path: Path = DEFAULT_SQL_PATH,
) -> List[Dict[str, Any]]:
    """Execute a named query from sql/analytics.sql and return rows as dicts."""
    queries = load_named_queries(sql_path=sql_path)
    if query_name not in queries:
        available = ", ".join(sorted(queries.keys()))
        raise KeyError(f"Unknown query {query_name!r}. Available: {available}")

    return _execute_rows(db_path, queries[query_name])


def get_overview_kpis(db_path: Path) -> Dict[str, Any]:
    """Return high-level portfolio KPIs and phase breakdown from the SQLite database."""
    summary_sql = """
        SELECT
            COUNT(*) AS total_trials,
            SUM(CASE WHEN overall_status = 'RECRUITING' THEN 1 ELSE 0 END) AS recruiting_trials,
            SUM(CASE WHEN overall_status = 'COMPLETED' THEN 1 ELSE 0 END) AS completed_trials,
            SUM(CASE WHEN overall_status IN ('TERMINATED', 'WITHDRAWN') THEN 1 ELSE 0 END) AS terminated_trials,
            SUM(CASE WHEN overall_status IN ('COMPLETED', 'TERMINATED', 'WITHDRAWN') THEN 1 ELSE 0 END) AS resolved_trials,
            COALESCE(SUM(COALESCE(enrollment_count, 0)), 0) AS total_enrollment,
            ROUND(AVG(enrollment_count), 1) AS avg_enrollment,
            COUNT(DISTINCT therapeutic_area) AS therapeutic_areas
        FROM trials
    """
    nc_sql = """
        SELECT
            COUNT(DISTINCT CASE
                WHEN LOWER(COALESCE(state, '')) IN ('north carolina', 'nc') THEN nct_id
            END) AS nc_trials,
            COUNT(*) AS total_sites
        FROM trial_locations
    """
    phase_sql = """
        SELECT
            phase,
            COUNT(*) AS trial_count
        FROM trials
        GROUP BY phase
        ORDER BY trial_count DESC, phase ASC
    """

    with _open_connection(db_path) as conn:
        with contextlib.closing(conn.cursor()) as cur:
            cur.execute(summary_sql)
            summary = dict(cur.fetchone() or {})
            cur.execute(nc_sql)
            loc_summary = dict(cur.fetchone() or {})
            cur.execute(phase_sql)
            phase_rows = [dict(row) for row in cur.fetchall()]

    total_trials = int(summary.get("total_trials") or 0)
    recruiting_trials = int(summary.get("recruiting_trials") or 0)
    completed_trials = int(summary.get("completed_trials") or 0)
    terminated_trials = int(summary.get("terminated_trials") or 0)
    resolved_trials = int(summary.get("resolved_trials") or 0)
    termination_rate = (
        round(100.0 * terminated_trials / resolved_trials, 2)
        if resolved_trials > 0
        else 0.0
    )

    return {
        "total_trials": total_trials,
        "recruiting_trials": recruiting_trials,
        "completed_trials": completed_trials,
        "terminated_trials": terminated_trials,
        "resolved_trials": resolved_trials,
        "overall_termination_rate_pct": termination_rate,
        "total_enrollment": int(summary.get("total_enrollment") or 0),
        "avg_enrollment": float(summary.get("avg_enrollment") or 0.0),
        "therapeutic_areas": int(summary.get("therapeutic_areas") or 0),
        "nc_trials": int(loc_summary.get("nc_trials") or 0),
        "total_sites": int(loc_summary.get("total_sites") or 0),
        "phase_breakdown": phase_rows,
    }


def _normalize_filter(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned.lower() == "all":
        return None
    return cleaned


def search_trials(
    db_path: Path,
    therapeutic_area: Optional[str] = None,
    phase: Optional[str] = None,
    status: Optional[str] = None,
    sponsor_class: Optional[str] = None,
    nc_only: bool = False,
    search: Optional[str] = None,
    limit: int = 250,
) -> List[Dict[str, Any]]:
    """Filter trials using parameterized SQL and attach a primary site for mapping."""
    where_clauses: List[str] = []
    params: List[Any] = [1 if nc_only else 0]

    area_val = _normalize_filter(therapeutic_area)
    if area_val is not None:
        where_clauses.append("t.therapeutic_area = ?")
        params.append(area_val)

    phase_val = _normalize_filter(phase)
    if phase_val is not None:
        where_clauses.append("t.phase = ?")
        params.append(phase_val)

    status_val = _normalize_filter(status)
    if status_val is not None:
        where_clauses.append("t.overall_status = ?")
        params.append(status_val)

    sponsor_val = _normalize_filter(sponsor_class)
    if sponsor_val is not None:
        where_clauses.append("t.sponsor_class = ?")
        params.append(sponsor_val)

    if nc_only:
        where_clauses.append(
            "EXISTS ("
            "SELECT 1 FROM trial_locations AS nl "
            "WHERE nl.nct_id = t.nct_id "
            "AND LOWER(COALESCE(nl.state, '')) IN ('north carolina', 'nc')"
            ")"
        )

    search_val = search.strip().lower() if isinstance(search, str) else ""
    if search_val:
        like_term = f"%{search_val}%"
        where_clauses.append(
            "("
            "LOWER(t.nct_id) LIKE ? "
            "OR LOWER(t.brief_title) LIKE ? "
            "OR LOWER(t.sponsor_name) LIKE ? "
            "OR EXISTS ("
            "SELECT 1 FROM trial_conditions AS tc "
            "WHERE tc.nct_id = t.nct_id AND LOWER(tc.condition) LIKE ?"
            ")"
            ")"
        )
        params.extend([like_term, like_term, like_term, like_term])

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
    safe_limit = max(1, int(limit))
    params.append(safe_limit)

    sql = f"""
        WITH ranked_sites AS (
            SELECT
                nct_id,
                facility,
                city,
                state,
                country,
                latitude,
                longitude,
                ROW_NUMBER() OVER (
                    PARTITION BY nct_id
                    ORDER BY
                        CASE
                            WHEN ? = 1 AND LOWER(COALESCE(state, '')) IN ('north carolina', 'nc')
                            THEN 0 ELSE 1
                        END,
                        CASE WHEN latitude IS NOT NULL AND longitude IS NOT NULL THEN 0 ELSE 1 END,
                        id ASC
                ) AS rn
            FROM trial_locations
        )
        SELECT
            t.nct_id,
            t.therapeutic_area,
            t.brief_title,
            t.overall_status,
            t.phase,
            t.study_type,
            t.enrollment_count,
            t.sponsor_name,
            t.sponsor_class,
            t.start_date,
            t.start_year,
            t.has_results,
            rs.facility,
            rs.city,
            rs.state,
            rs.country,
            rs.latitude,
            rs.longitude
        FROM trials AS t
        LEFT JOIN ranked_sites AS rs
            ON rs.nct_id = t.nct_id AND rs.rn = 1
        {where_sql}
        ORDER BY t.start_year DESC, t.nct_id ASC
        LIMIT ?
    """

    return _execute_rows(db_path, sql, tuple(params))
