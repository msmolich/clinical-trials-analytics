"""Comprehensive stdlib unittest suite for Clinical Trials Analytics."""

from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from src.analytics import (
    get_overview_kpis,
    load_named_queries,
    run_query,
    search_trials,
)
from src.db import get_connection, init_db, upsert_trials
from src.etl import (
    generate_seed_records,
    ingest,
    normalize_date,
    normalize_phase,
    parse_study,
)
from src.model import (
    LEAKAGE_COLUMNS,
    PRE_LAUNCH_FEATURES,
    assert_no_leakage,
    build_inference_record,
)


class TestEtlParsing(unittest.TestCase):
    """Tests for date, phase, coordinate, and study parsing helpers."""

    def test_normalize_date_formats_and_invalid_inputs(self) -> None:
        self.assertEqual(normalize_date("2023-07-19"), ("2023-07-19", 2023))
        self.assertEqual(normalize_date("2023-07"), ("2023-07-01", 2023))
        self.assertEqual(normalize_date("2023"), ("2023-01-01", 2023))
        self.assertEqual(normalize_date("  2021-02  "), ("2021-02-01", 2021))

        for bad in ("", "   ", None, 2023, "not-a-date", "2023-13-01", "2023-02-30", "1850-01-01"):
            with self.subTest(bad=bad):
                self.assertEqual(normalize_date(bad), (None, None))

    def test_normalize_phase_variants(self) -> None:
        self.assertEqual(normalize_phase(["PHASE2", "PHASE3"]), "PHASE2/PHASE3")
        self.assertEqual(normalize_phase(["PHASE1"]), "PHASE1")
        self.assertEqual(normalize_phase(["phase 1", "PHASE1", "NA"]), "PHASE1")
        self.assertEqual(normalize_phase("PHASE1 / PHASE2"), "PHASE1/PHASE2")

        for empty_like in (None, [], ["NA"], ["N/A"], ["NOT_APPLICABLE"], "", "NA"):
            with self.subTest(empty_like=empty_like):
                self.assertEqual(normalize_phase(empty_like), "NOT_APPLICABLE")

    def test_parse_study_partial_dates_multiphase_and_invalid_coords(self) -> None:
        raw_study = {
            "hasResults": True,
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT00001234",
                    "briefTitle": "Phase 2/3 Study in NSCLC",
                },
                "statusModule": {
                    "overallStatus": "completed",
                    "startDateStruct": {"date": "2021-08"},
                    "completionDateStruct": {"date": "2024"},
                },
                "designModule": {
                    "phases": ["PHASE2", "PHASE3"],
                    "studyType": "interventional",
                    "enrollmentInfo": {"count": 240},
                },
                "sponsorCollaboratorsModule": {
                    "leadSponsor": {"name": "Duke University", "class": "other"}
                },
                "conditionsModule": {
                    "conditions": ["Non-Small Cell Lung Cancer", "Non-Small Cell Lung Cancer"]
                },
                "armsInterventionsModule": {
                    "interventions": [
                        {"type": "drug", "name": "Pembrolizumab"},
                        {"type": "drug", "name": "Pembrolizumab"},
                    ]
                },
                "contactsLocationsModule": {
                    "locations": [
                        {
                            "facility": "Duke University Medical Center",
                            "city": "Durham",
                            "state": "North Carolina",
                            "country": "United States",
                            "geoPoint": {"lat": 36.0071, "lon": -78.9378},
                        },
                        {
                            "facility": "Out of Bounds Lat",
                            "city": "Nowhere",
                            "state": "NC",
                            "country": "United States",
                            "geoPoint": {"lat": 95.0, "lon": -78.0},
                        },
                        {
                            "facility": "Out of Bounds Lon",
                            "city": "Nowhere2",
                            "state": "NC",
                            "country": "United States",
                            "geoPoint": {"lat": 35.0, "lon": -181.5},
                        },
                        {
                            "facility": "NaN Coords",
                            "city": "Nowhere3",
                            "state": "NC",
                            "country": "United States",
                            "geoPoint": {"lat": float("nan"), "lon": -79.0},
                        },
                    ]
                },
            },
        }

        parsed = parse_study(raw_study, "Oncology")
        self.assertIsNotNone(parsed)
        assert parsed is not None

        self.assertEqual(parsed["nct_id"], "NCT00001234")
        self.assertEqual(parsed["therapeutic_area"], "Oncology")
        self.assertEqual(parsed["overall_status"], "COMPLETED")
        self.assertEqual(parsed["phase"], "PHASE2/PHASE3")
        self.assertEqual(parsed["study_type"], "INTERVENTIONAL")
        self.assertEqual(parsed["sponsor_class"], "OTHER")
        self.assertEqual(parsed["start_date"], "2021-08-01")
        self.assertEqual(parsed["start_year"], 2021)
        self.assertEqual(parsed["completion_date"], "2024-01-01")
        self.assertEqual(parsed["has_results"], 1)
        self.assertEqual(parsed["conditions"], ["Non-Small Cell Lung Cancer"])
        self.assertEqual(len(parsed["interventions"]), 1)
        self.assertEqual(len(parsed["locations"]), 4)

        self.assertEqual(parsed["locations"][0]["latitude"], 36.0071)
        self.assertEqual(parsed["locations"][0]["longitude"], -78.9378)
        for idx in (1, 2, 3):
            self.assertIsNone(parsed["locations"][idx]["latitude"])
            self.assertIsNone(parsed["locations"][idx]["longitude"])

        self.assertIsNone(parse_study({}, "Oncology"))
        self.assertIsNone(parse_study({"protocolSection": {"identificationModule": {}}}, "Oncology"))


class TestSqliteSchemaAndUpsert(unittest.TestCase):
    """Tests for normalized 4-table SQLite schema, cascade deletes, and Windows temp cleanup."""

    def test_schema_foreign_keys_cascade_and_idempotent_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "nested" / "clinical_trials.db"
            init_db(db_path)

            with get_connection(db_path) as conn:
                fk_status = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
                self.assertEqual(fk_status, 1)

                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';"
                    ).fetchall()
                }
                self.assertEqual(
                    tables,
                    {"trials", "trial_conditions", "trial_interventions", "trial_locations"},
                )

                indexes = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%';"
                    ).fetchall()
                }
                self.assertTrue(
                    {
                        "idx_trials_area_status_phase",
                        "idx_trials_sponsor",
                        "idx_locations_state",
                    }.issubset(indexes)
                )

            seed_records = generate_seed_records(n_trials=12, seed=42)
            first_summary = upsert_trials(db_path, seed_records + [{"brief_title": "Missing NCT"}])
            self.assertEqual(first_summary["trials_upserted"], 12)
            self.assertEqual(first_summary["skipped"], 1)

            # Second upsert of the same records must be idempotent
            second_summary = upsert_trials(db_path, seed_records)
            self.assertEqual(second_summary["trials_upserted"], 12)

            with get_connection(db_path) as conn:
                trial_count = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
                cond_count = conn.execute("SELECT COUNT(*) FROM trial_conditions").fetchone()[0]
                int_count = conn.execute("SELECT COUNT(*) FROM trial_interventions").fetchone()[0]
                loc_count = conn.execute("SELECT COUNT(*) FROM trial_locations").fetchone()[0]

                self.assertEqual(trial_count, 12)
                self.assertEqual(cond_count, first_summary["conditions"])
                self.assertEqual(int_count, first_summary["interventions"])
                self.assertEqual(loc_count, first_summary["locations"])

                # Verify ON DELETE CASCADE removes child records
                target_nct = seed_records[0]["nct_id"]
                conn.execute("DELETE FROM trials WHERE nct_id = ?", (target_nct,))
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM trial_conditions WHERE nct_id = ?", (target_nct,)
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM trial_interventions WHERE nct_id = ?", (target_nct,)
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    conn.execute(
                        "SELECT COUNT(*) FROM trial_locations WHERE nct_id = ?", (target_nct,)
                    ).fetchone()[0],
                    0,
                )

    def test_ingest_fallback_to_seed_and_temp_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "fallback.db"
            with patch("src.etl.fetch_studies", side_effect=RuntimeError("Network disabled")):
                summary = ingest(db_path=db_path, use_seed_only=False, max_per_area=10)

            self.assertEqual(summary["trials_upserted"], 120)
            self.assertGreater(summary["locations"], 0)


class TestSqlAnalyticsAndSearch(unittest.TestCase):
    """Tests for the 5 named SQL queries, KPI summary, and parameterized search."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "analytics_test.db"
        ingest(db_path=self.db_path, use_seed_only=True)

    def tearDown(self) -> None:
        # Verifies no dangling SQLite handles remain open on Windows (WinError 32).
        self._tmpdir.cleanup()

    def test_all_five_named_queries_execute_cleanly(self) -> None:
        queries = load_named_queries()
        expected_names = {
            "phase_attrition_by_sponsor",
            "top_sponsors_by_area",
            "enrollment_trends_rolling",
            "nc_rtp_site_leaderboard",
            "ml_training_dataset",
        }
        self.assertEqual(set(queries.keys()), expected_names)

        with self.assertRaises(KeyError):
            run_query(self.db_path, "nonexistent_query")

        # 1. phase_attrition_by_sponsor
        attrition = run_query(self.db_path, "phase_attrition_by_sponsor")
        self.assertGreater(len(attrition), 0)
        for row in attrition:
            self.assertEqual(
                row["total_resolved"],
                row["completed_count"] + row["terminated_count"],
            )
            self.assertGreaterEqual(row["termination_rate_pct"], 0.0)
            self.assertLessEqual(row["termination_rate_pct"], 100.0)

        # 2. top_sponsors_by_area
        top_sponsors = run_query(self.db_path, "top_sponsors_by_area")
        self.assertGreater(len(top_sponsors), 0)
        areas_seen = set()
        for row in top_sponsors:
            areas_seen.add(row["therapeutic_area"])
            self.assertIn("area_rank", row)
            self.assertGreaterEqual(row["area_rank"], 1)
            self.assertLessEqual(row["area_rank"], 5)
        self.assertEqual(areas_seen, {"Oncology", "Neurology", "Cardiology", "Immunology"})

        # 3. enrollment_trends_rolling
        trends = run_query(self.db_path, "enrollment_trends_rolling")
        self.assertGreater(len(trends), 0)
        years = [row["start_year"] for row in trends]
        self.assertEqual(years, sorted(years))
        self.assertTrue(all(2015 <= y <= 2026 for y in years))
        for idx, row in enumerate(trends):
            self.assertIsNotNone(row["rolling_3yr_avg_enrollment"])
            window_vals = [trends[j]["avg_enrollment"] for j in range(max(0, idx - 2), idx + 1)]
            expected_rolling = round(sum(window_vals) / len(window_vals), 1)
            self.assertAlmostEqual(row["rolling_3yr_avg_enrollment"], expected_rolling, places=1)

        # 4. nc_rtp_site_leaderboard
        nc_sites = run_query(self.db_path, "nc_rtp_site_leaderboard")
        self.assertGreater(len(nc_sites), 0)
        cities = {row["city"] for row in nc_sites}
        self.assertTrue(
            cities.intersection({"Durham", "Chapel Hill", "Raleigh", "Research Triangle Park", "Cary", "Winston-Salem"})
        )
        for row in nc_sites:
            self.assertEqual(row["state"], "North Carolina")
            self.assertGreater(row["total_trials"], 0)

        # 5. ml_training_dataset
        ml_rows = run_query(self.db_path, "ml_training_dataset")
        self.assertGreater(len(ml_rows), 0)
        targets = {row["target"] for row in ml_rows}
        self.assertEqual(targets, {0, 1})

        cols = set(ml_rows[0].keys())
        self.assertTrue(set(PRE_LAUNCH_FEATURES).issubset(cols))
        self.assertTrue(cols.isdisjoint(LEAKAGE_COLUMNS))
        assert_no_leakage(cols)

    def test_overview_kpis_and_parameterized_search(self) -> None:
        kpis = get_overview_kpis(self.db_path)
        self.assertEqual(kpis["total_trials"], 120)
        self.assertEqual(kpis["therapeutic_areas"], 4)
        self.assertEqual(
            kpis["resolved_trials"],
            kpis["completed_trials"] + kpis["terminated_trials"],
        )
        self.assertGreater(kpis["nc_trials"], 0)
        self.assertGreater(kpis["total_sites"], 0)
        self.assertGreater(len(kpis["phase_breakdown"]), 0)

        nc_results = search_trials(self.db_path, nc_only=True, limit=200)
        self.assertGreater(len(nc_results), 0)
        for row in nc_results:
            self.assertIn((row["state"] or "").lower(), {"north carolina", "nc"})

        oncology_phase2 = search_trials(
            self.db_path,
            therapeutic_area="Oncology",
            phase="PHASE2",
            limit=100,
        )
        self.assertGreater(len(oncology_phase2), 0)
        for row in oncology_phase2:
            self.assertEqual(row["therapeutic_area"], "Oncology")
            self.assertEqual(row["phase"], "PHASE2")

        duke_matches = search_trials(self.db_path, search="Duke", limit=100)
        self.assertGreater(len(duke_matches), 0)

        # Verify parameterization prevents SQL injection
        injection_attempt = search_trials(self.db_path, search="' OR '1'='1", limit=100)
        self.assertEqual(injection_attempt, [])


class TestLeakageGuardsAndInferenceRecord(unittest.TestCase):
    """Tests for ML target leakage assertions and inference feature construction."""

    def test_assert_no_leakage_blocks_forbidden_columns(self) -> None:
        assert_no_leakage(PRE_LAUNCH_FEATURES)

        for leaked_col in ("completion_date", "has_results", "overall_status", "why_stopped"):
            with self.subTest(leaked_col=leaked_col):
                with self.assertRaises(ValueError):
                    assert_no_leakage([*PRE_LAUNCH_FEATURES, leaked_col])

        with self.assertRaises(ValueError):
            assert_no_leakage(["  COMPLETION_DATE  "])

    def test_build_inference_record_shape_and_normalization(self) -> None:
        record = build_inference_record(
            therapeutic_area="Neurology",
            phase="PHASE3",
            study_type="INTERVENTIONAL",
            sponsor_class="NIH",
            enrollment_count=300,
            start_year=2025,
            num_sites=4,
            has_nc_site=True,
            num_interventions=2,
            num_conditions=1,
        )
        self.assertEqual(list(record.keys()), PRE_LAUNCH_FEATURES)
        self.assertEqual(record["has_nc_site"], 1)
        assert_no_leakage(record.keys())


if __name__ == "__main__":
    unittest.main()
