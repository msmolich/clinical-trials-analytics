"""SQLite schema management and idempotent upsert utilities."""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS trials (
    nct_id TEXT PRIMARY KEY,
    therapeutic_area TEXT NOT NULL,
    brief_title TEXT NOT NULL,
    overall_status TEXT NOT NULL,
    phase TEXT NOT NULL,
    study_type TEXT NOT NULL,
    enrollment_count INTEGER,
    sponsor_name TEXT NOT NULL,
    sponsor_class TEXT NOT NULL,
    start_date TEXT,
    start_year INTEGER,
    completion_date TEXT,
    has_results INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS trial_conditions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nct_id TEXT NOT NULL REFERENCES trials(nct_id) ON DELETE CASCADE,
    condition TEXT NOT NULL,
    UNIQUE(nct_id, condition)
);

CREATE TABLE IF NOT EXISTS trial_interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nct_id TEXT NOT NULL REFERENCES trials(nct_id) ON DELETE CASCADE,
    intervention_type TEXT NOT NULL,
    intervention_name TEXT NOT NULL,
    UNIQUE(nct_id, intervention_type, intervention_name)
);

CREATE TABLE IF NOT EXISTS trial_locations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nct_id TEXT NOT NULL REFERENCES trials(nct_id) ON DELETE CASCADE,
    facility TEXT,
    city TEXT,
    state TEXT,
    country TEXT,
    latitude REAL,
    longitude REAL,
    UNIQUE(nct_id, facility, city, state)
);

CREATE INDEX IF NOT EXISTS idx_trials_area_status_phase
    ON trials(therapeutic_area, overall_status, phase);

CREATE INDEX IF NOT EXISTS idx_trials_sponsor
    ON trials(sponsor_class, sponsor_name);

CREATE INDEX IF NOT EXISTS idx_locations_state
    ON trial_locations(state, city);
"""

UPSERT_TRIAL_SQL = """
INSERT INTO trials (
    nct_id,
    therapeutic_area,
    brief_title,
    overall_status,
    phase,
    study_type,
    enrollment_count,
    sponsor_name,
    sponsor_class,
    start_date,
    start_year,
    completion_date,
    has_results
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(nct_id) DO UPDATE SET
    therapeutic_area = excluded.therapeutic_area,
    brief_title = excluded.brief_title,
    overall_status = excluded.overall_status,
    phase = excluded.phase,
    study_type = excluded.study_type,
    enrollment_count = excluded.enrollment_count,
    sponsor_name = excluded.sponsor_name,
    sponsor_class = excluded.sponsor_class,
    start_date = excluded.start_date,
    start_year = excluded.start_year,
    completion_date = excluded.completion_date,
    has_results = excluded.has_results;
"""


@contextmanager
def get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a foreign-key-enabled SQLite connection and always close it on exit."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with conn:
            yield conn
    finally:
        # Explicit close prevents Windows file-handle locks (WinError 32).
        conn.close()


def init_db(db_path: Path) -> None:
    """Create normalized clinical trials tables and analytical indexes."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def _clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _dedupe_conditions(raw_conditions: Iterable[Any]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in raw_conditions or ():
        cond = _clean_text(item)
        if cond and cond not in seen:
            seen.add(cond)
            result.append(cond)
    return result


def _dedupe_interventions(raw_interventions: Iterable[Any]) -> List[Tuple[str, str]]:
    seen = set()
    result: List[Tuple[str, str]] = []
    for item in raw_interventions or ():
        if not isinstance(item, dict):
            continue
        itype = _clean_text(item.get("intervention_type") or item.get("type")) or "OTHER"
        iname = _clean_text(item.get("intervention_name") or item.get("name"))
        if not iname:
            continue
        key = (itype, iname)
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def _dedupe_locations(
    raw_locations: Iterable[Any],
) -> List[Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[float], Optional[float]]]:
    seen = set()
    result: List[Tuple[Optional[str], Optional[str], Optional[str], Optional[str], Optional[float], Optional[float]]] = []
    for item in raw_locations or ():
        if not isinstance(item, dict):
            continue
        facility = _clean_text(item.get("facility"))
        city = _clean_text(item.get("city"))
        state = _clean_text(item.get("state"))
        country = _clean_text(item.get("country"))
        if not any((facility, city, state, country)):
            continue
        lat = item.get("latitude")
        lon = item.get("longitude")
        key = (facility, city, state)
        if key not in seen:
            seen.add(key)
            result.append((facility, city, state, country, lat, lon))
    return result


def upsert_trials(db_path: Path, records: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """Idempotently upsert trials and replace their child rows per nct_id."""
    init_db(db_path)

    counts = {
        "trials_upserted": 0,
        "conditions": 0,
        "interventions": 0,
        "locations": 0,
        "skipped": 0,
    }

    with get_connection(db_path) as conn:
        for record in records:
            if not isinstance(record, dict):
                counts["skipped"] += 1
                continue

            nct_id = _clean_text(record.get("nct_id"))
            if not nct_id:
                counts["skipped"] += 1
                continue

            therapeutic_area = _clean_text(record.get("therapeutic_area")) or "Unknown"
            brief_title = _clean_text(record.get("brief_title")) or "Untitled Study"
            overall_status = _clean_text(record.get("overall_status")) or "UNKNOWN"
            phase = _clean_text(record.get("phase")) or "NOT_APPLICABLE"
            study_type = _clean_text(record.get("study_type")) or "UNKNOWN"
            sponsor_name = _clean_text(record.get("sponsor_name")) or "Unknown Sponsor"
            sponsor_class = _clean_text(record.get("sponsor_class")) or "OTHER"

            enrollment_raw = record.get("enrollment_count")
            enrollment_count: Optional[int]
            if enrollment_raw is None or isinstance(enrollment_raw, bool):
                enrollment_count = None
            else:
                try:
                    enrollment_count = int(enrollment_raw)
                except (TypeError, ValueError):
                    enrollment_count = None

            start_date = _clean_text(record.get("start_date"))
            start_year_raw = record.get("start_year")
            start_year: Optional[int]
            if start_year_raw is None or isinstance(start_year_raw, bool):
                start_year = None
            else:
                try:
                    start_year = int(start_year_raw)
                except (TypeError, ValueError):
                    start_year = None

            completion_date = _clean_text(record.get("completion_date"))
            has_results = 1 if record.get("has_results") else 0

            conn.execute(
                UPSERT_TRIAL_SQL,
                (
                    nct_id,
                    therapeutic_area,
                    brief_title,
                    overall_status,
                    phase,
                    study_type,
                    enrollment_count,
                    sponsor_name,
                    sponsor_class,
                    start_date,
                    start_year,
                    completion_date,
                    has_results,
                ),
            )
            counts["trials_upserted"] += 1

            conn.execute("DELETE FROM trial_conditions WHERE nct_id = ?", (nct_id,))
            conn.execute("DELETE FROM trial_interventions WHERE nct_id = ?", (nct_id,))
            conn.execute("DELETE FROM trial_locations WHERE nct_id = ?", (nct_id,))

            conditions = _dedupe_conditions(record.get("conditions") or ())
            if conditions:
                conn.executemany(
                    "INSERT OR IGNORE INTO trial_conditions (nct_id, condition) VALUES (?, ?)",
                    [(nct_id, cond) for cond in conditions],
                )
                counts["conditions"] += len(conditions)

            interventions = _dedupe_interventions(record.get("interventions") or ())
            if interventions:
                conn.executemany(
                    "INSERT OR IGNORE INTO trial_interventions (nct_id, intervention_type, intervention_name) VALUES (?, ?, ?)",
                    [(nct_id, itype, iname) for itype, iname in interventions],
                )
                counts["interventions"] += len(interventions)

            locations = _dedupe_locations(record.get("locations") or ())
            if locations:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO trial_locations (
                        nct_id, facility, city, state, country, latitude, longitude
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(nct_id, fac, city, state, country, lat, lon) for fac, city, state, country, lat, lon in locations],
                )
                counts["locations"] += len(locations)

    return counts
