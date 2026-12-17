"""ClinicalTrials.gov v2 ETL pipeline and deterministic offline seed generator."""

import argparse
from datetime import date
import json
import math
from pathlib import Path
import random
import re
import socket
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from src.db import init_db, upsert_trials

API_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
DEFAULT_DB_PATH = Path("data/clinical_trials.db")

THERAPEUTIC_AREAS: Dict[str, str] = {
    "Oncology": "Cancer OR Oncology",
    "Neurology": "Neurology OR Alzheimer OR Parkinson OR Stroke",
    "Cardiology": "Cardiology OR Heart Failure OR Coronary",
    "Immunology": "Immunology OR Autoimmune OR Rheumatoid Arthritis",
}

API_FIELDS: Tuple[str, ...] = (
    "protocolSection.identificationModule.nctId",
    "protocolSection.identificationModule.briefTitle",
    "protocolSection.identificationModule.officialTitle",
    "protocolSection.statusModule.overallStatus",
    "protocolSection.statusModule.startDateStruct",
    "protocolSection.statusModule.completionDateStruct",
    "protocolSection.statusModule.primaryCompletionDateStruct",
    "protocolSection.designModule.phases",
    "protocolSection.designModule.studyType",
    "protocolSection.designModule.enrollmentInfo",
    "protocolSection.sponsorCollaboratorsModule.leadSponsor",
    "protocolSection.conditionsModule.conditions",
    "protocolSection.armsInterventionsModule.interventions",
    "protocolSection.contactsLocationsModule.locations",
    "hasResults",
)

_DATE_YMD_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATE_YM_RE = re.compile(r"^(\d{4})-(\d{2})$")
_DATE_Y_RE = re.compile(r"^(\d{4})$")
_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}


def normalize_date(raw: Any) -> Tuple[Optional[str], Optional[int]]:
    """Normalize YYYY, YYYY-MM, or YYYY-MM-DD dates into (ISO date, year)."""
    if not isinstance(raw, str):
        return None, None
    text = raw.strip()
    if not text:
        return None, None

    match_ymd = _DATE_YMD_RE.match(text)
    if match_ymd:
        year, month, day = int(match_ymd.group(1)), int(match_ymd.group(2)), int(match_ymd.group(3))
        if not (1900 <= year <= 2100):
            return None, None
        try:
            parsed = date(year, month, day)
        except ValueError:
            return None, None
        return parsed.isoformat(), year

    match_ym = _DATE_YM_RE.match(text)
    if match_ym:
        year, month = int(match_ym.group(1)), int(match_ym.group(2))
        if not (1900 <= year <= 2100) or not (1 <= month <= 12):
            return None, None
        return f"{year:04d}-{month:02d}-01", year

    match_y = _DATE_Y_RE.match(text)
    if match_y:
        year = int(match_y.group(1))
        if not (1900 <= year <= 2100):
            return None, None
        return f"{year:04d}-01-01", year

    return None, None


def normalize_phase(phases: Any) -> str:
    """Normalize phase values into slash-joined canonical strings or NOT_APPLICABLE."""
    if phases is None:
        return "NOT_APPLICABLE"

    if isinstance(phases, str):
        raw_items: Iterable[str] = [part for part in phases.split("/")]
    elif isinstance(phases, Iterable):
        raw_items = [str(item) for item in phases if item is not None]
    else:
        return "NOT_APPLICABLE"

    ignored = {"", "NA", "N/A", "NONE", "NOT_APPLICABLE"}
    cleaned: List[str] = []
    seen = set()
    for item in raw_items:
        token = item.strip().upper().replace(" ", "")
        if token in ignored:
            continue
        if token not in seen:
            seen.add(token)
            cleaned.append(token)

    if not cleaned:
        return "NOT_APPLICABLE"
    return "/".join(cleaned)


def _validate_coords(geo_point: Any) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(geo_point, dict):
        return None, None
    raw_lat = geo_point.get("lat")
    raw_lon = geo_point.get("lon")
    if raw_lat is None or raw_lon is None:
        return None, None
    if isinstance(raw_lat, bool) or isinstance(raw_lon, bool):
        return None, None
    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None, None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None, None
    return lat, lon


def _clean_opt_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def parse_study(study: dict, therapeutic_area: str) -> Optional[dict]:
    """Parse a ClinicalTrials.gov v2 study JSON object into a normalized trial dict."""
    if not isinstance(study, dict):
        return None
    protocol = study.get("protocolSection")
    if not isinstance(protocol, dict):
        return None

    ident = protocol.get("identificationModule") or {}
    nct_id = _clean_opt_str(ident.get("nctId"))
    if not nct_id:
        return None

    brief_title = (
        _clean_opt_str(ident.get("briefTitle"))
        or _clean_opt_str(ident.get("officialTitle"))
        or "Untitled Study"
    )

    status_mod = protocol.get("statusModule") or {}
    overall_status = (_clean_opt_str(status_mod.get("overallStatus")) or "UNKNOWN").upper()
    start_raw = (status_mod.get("startDateStruct") or {}).get("date")
    start_date, start_year = normalize_date(start_raw)
    comp_raw = (status_mod.get("completionDateStruct") or {}).get("date") or (
        status_mod.get("primaryCompletionDateStruct") or {}
    ).get("date")
    completion_date, _ = normalize_date(comp_raw)

    design_mod = protocol.get("designModule") or {}
    phase = normalize_phase(design_mod.get("phases"))
    study_type = (_clean_opt_str(design_mod.get("studyType")) or "UNKNOWN").upper()

    enrollment_raw = (design_mod.get("enrollmentInfo") or {}).get("count")
    enrollment_count: Optional[int]
    if enrollment_raw is None or isinstance(enrollment_raw, bool):
        enrollment_count = None
    else:
        try:
            parsed_count = int(enrollment_raw)
            enrollment_count = parsed_count if parsed_count >= 0 else None
        except (TypeError, ValueError):
            enrollment_count = None

    sponsor_mod = protocol.get("sponsorCollaboratorsModule") or {}
    lead_sponsor = sponsor_mod.get("leadSponsor") or {}
    sponsor_name = _clean_opt_str(lead_sponsor.get("name")) or "Unknown Sponsor"
    sponsor_class = (_clean_opt_str(lead_sponsor.get("class")) or "OTHER").upper()

    conditions_mod = protocol.get("conditionsModule") or {}
    conditions: List[str] = []
    seen_conditions = set()
    for raw_cond in conditions_mod.get("conditions") or ():
        cond = _clean_opt_str(raw_cond)
        if cond and cond not in seen_conditions:
            seen_conditions.add(cond)
            conditions.append(cond)

    arms_mod = protocol.get("armsInterventionsModule") or {}
    interventions: List[Dict[str, str]] = []
    seen_interventions = set()
    for item in arms_mod.get("interventions") or ():
        if not isinstance(item, dict):
            continue
        itype = (_clean_opt_str(item.get("type")) or "OTHER").upper()
        iname = _clean_opt_str(item.get("name"))
        if not iname:
            continue
        key = (itype, iname)
        if key not in seen_interventions:
            seen_interventions.add(key)
            interventions.append({"intervention_type": itype, "intervention_name": iname})

    contacts_mod = protocol.get("contactsLocationsModule") or {}
    locations: List[Dict[str, Any]] = []
    seen_locations = set()
    for loc in contacts_mod.get("locations") or ():
        if not isinstance(loc, dict):
            continue
        facility = _clean_opt_str(loc.get("facility"))
        city = _clean_opt_str(loc.get("city"))
        state = _clean_opt_str(loc.get("state"))
        country = _clean_opt_str(loc.get("country"))
        if not any((facility, city, state, country)):
            continue
        lat, lon = _validate_coords(loc.get("geoPoint"))
        loc_key = (facility, city, state)
        if loc_key not in seen_locations:
            seen_locations.add(loc_key)
            locations.append(
                {
                    "facility": facility,
                    "city": city,
                    "state": state,
                    "country": country,
                    "latitude": lat,
                    "longitude": lon,
                }
            )

    return {
        "nct_id": nct_id,
        "therapeutic_area": therapeutic_area,
        "brief_title": brief_title,
        "overall_status": overall_status,
        "phase": phase,
        "study_type": study_type,
        "enrollment_count": enrollment_count,
        "sponsor_name": sponsor_name,
        "sponsor_class": sponsor_class,
        "start_date": start_date,
        "start_year": start_year,
        "completion_date": completion_date,
        "has_results": 1 if study.get("hasResults") else 0,
        "conditions": conditions,
        "interventions": interventions,
        "locations": locations,
    }


def _request_json_with_retry(url: str, timeout: int, max_retries: int = 3, base_delay: float = 1.0) -> Dict[str, Any]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "clinical-trials-analytics/1.0 (Python stdlib urllib)",
    }
    last_error: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        req = urllib_request.Request(url, headers=headers)
        try:
            with urllib_request.urlopen(req, timeout=timeout) as resp:
                payload = resp.read().decode("utf-8")
                return json.loads(payload)
        except urllib_error.HTTPError as exc:
            last_error = exc
            if exc.code not in _TRANSIENT_HTTP_CODES or attempt == max_retries:
                raise
        except (urllib_error.URLError, TimeoutError, socket.timeout, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt == max_retries:
                raise
        time.sleep(base_delay * (2 ** attempt))

    if last_error is not None:
        raise last_error
    return {}


def fetch_studies(
    query_cond: str,
    max_records: int = 500,
    page_size: int = 250,
    timeout: int = 20,
) -> List[dict]:
    """Fetch studies from ClinicalTrials.gov v2 API using field projection and cursor pagination."""
    if max_records <= 0:
        return []

    collected: List[dict] = []
    page_token: Optional[str] = None
    fields_param = ",".join(API_FIELDS)

    while len(collected) < max_records:
        current_page_size = max(1, min(page_size, max_records - len(collected)))
        params: Dict[str, Any] = {
            "query.cond": query_cond,
            "fields": fields_param,
            "pageSize": current_page_size,
            "format": "json",
        }
        if page_token:
            params["pageToken"] = page_token

        url = f"{API_BASE_URL}?{urllib_parse.urlencode(params)}"
        data = _request_json_with_retry(url, timeout=timeout)
        studies = data.get("studies") or []
        if not studies:
            break

        collected.extend(studies)
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    return collected[:max_records]


def generate_seed_records(n_trials: int = 120, seed: int = 42) -> List[dict]:
    """Generate a deterministic offline dataset with NC/RTP sites and termination signals."""
    if n_trials <= 0:
        return []

    rng = random.Random(seed)
    areas = list(THERAPEUTIC_AREAS.keys())

    area_conditions = {
        "Oncology": ["Non-Small Cell Lung Cancer", "Breast Carcinoma", "Colorectal Neoplasms", "Melanoma", "Acute Myeloid Leukemia"],
        "Neurology": ["Alzheimer Disease", "Parkinson Disease", "Multiple Sclerosis", "Ischemic Stroke", "Refractory Epilepsy"],
        "Cardiology": ["Heart Failure", "Coronary Artery Disease", "Atrial Fibrillation", "Hypertrophic Cardiomyopathy", "Pulmonary Hypertension"],
        "Immunology": ["Rheumatoid Arthritis", "Systemic Lupus Erythematosus", "Crohn Disease", "Psoriatic Arthritis", "Atopic Dermatitis"],
    }

    area_interventions = {
        "Oncology": [("DRUG", "Pembrolizumab"), ("DRUG", "Osimertinib"), ("BIOLOGICAL", "Trastuzumab Deruxtecan"), ("DRUG", "Carboplatin"), ("RADIATION", "Stereotactic Body Radiotherapy")],
        "Neurology": [("DRUG", "Lecanemab"), ("DRUG", "Levodopa-Carbidopa"), ("BIOLOGICAL", "Ocrelizumab"), ("DEVICE", "Deep Brain Stimulation"), ("DRUG", "Cenobamate")],
        "Cardiology": [("DRUG", "Empagliflozin"), ("DRUG", "Sacubitril-Valsartan"), ("DEVICE", "Transcatheter Mitral Valve"), ("DRUG", "Inclisiran"), ("PROCEDURE", "Catheter Ablation")],
        "Immunology": [("BIOLOGICAL", "Adalimumab"), ("DRUG", "Upadacitinib"), ("BIOLOGICAL", "Anifrolumab"), ("DRUG", "Tofacitinib"), ("BIOLOGICAL", "Dupilumab")],
    }

    sponsors_by_class = {
        "INDUSTRY": [
            "Pfizer",
            "Novartis Pharmaceuticals",
            "Eli Lilly and Company",
            "Merck Sharp & Dohme",
            "Bristol-Myers Squibb",
            "AstraZeneca",
        ],
        "NIH": [
            "National Cancer Institute (NCI)",
            "National Institute of Neurological Disorders and Stroke (NINDS)",
            "National Heart, Lung, and Blood Institute (NHLBI)",
            "National Institute of Allergy and Infectious Diseases (NIAID)",
        ],
        "OTHER": [
            "Duke University",
            "University of North Carolina, Chapel Hill",
            "Wake Forest University Health Sciences",
            "UNC Lineberger Comprehensive Cancer Center",
            "RTI Health Solutions",
        ],
    }

    nc_facilities = [
        ("UNC Lineberger Comprehensive Cancer Center", "Chapel Hill", "North Carolina", "United States", 35.9049, -79.0469),
        ("UNC Medical Center", "Chapel Hill", "North Carolina", "United States", 35.9044, -79.0510),
        ("Duke University Medical Center", "Durham", "North Carolina", "United States", 36.0071, -78.9378),
        ("Duke Clinical Research Institute", "Durham", "North Carolina", "United States", 35.9975, -78.9022),
        ("Wake Forest Baptist Medical Center", "Winston-Salem", "North Carolina", "United States", 36.0894, -80.2683),
        ("RTI International Clinical Site", "Research Triangle Park", "North Carolina", "United States", 35.8992, -78.8636),
        ("UNC Rex Healthcare", "Raleigh", "North Carolina", "United States", 35.8169, -78.6978),
        ("Cary Clinical Research Center", "Cary", "North Carolina", "United States", 35.7915, -78.7811),
    ]

    national_facilities = [
        ("Dana-Farber Cancer Institute", "Boston", "Massachusetts", "United States", 42.3376, -71.1082),
        ("Memorial Sloan Kettering Cancer Center", "New York", "New York", "United States", 40.7644, -73.9569),
        ("MD Anderson Cancer Center", "Houston", "Texas", "United States", 29.7070, -95.3970),
        ("Mayo Clinic", "Rochester", "Minnesota", "United States", 44.0225, -92.4669),
        ("NIH Clinical Center", "Bethesda", "Maryland", "United States", 39.0005, -77.1050),
        ("UCSF Medical Center", "San Francisco", "California", "United States", 37.7631, -122.4586),
        ("Northwestern Memorial Hospital", "Chicago", "Illinois", "United States", 41.8948, -87.6214),
    ]

    phases = ["PHASE1", "PHASE2", "PHASE3", "PHASE4", "PHASE1/PHASE2", "PHASE2/PHASE3"]
    phase_weights = [0.18, 0.28, 0.24, 0.12, 0.10, 0.08]
    sponsor_classes = ["INDUSTRY", "NIH", "OTHER"]
    sponsor_weights = [0.52, 0.18, 0.30]

    phase_risk = {
        "PHASE1": 0.95,
        "PHASE1/PHASE2": 0.70,
        "PHASE2": 0.55,
        "PHASE2/PHASE3": 0.10,
        "PHASE3": -0.75,
        "PHASE4": -1.10,
        "NOT_APPLICABLE": -0.55,
    }
    area_risk = {
        "Oncology": 0.35,
        "Neurology": 0.25,
        "Cardiology": -0.25,
        "Immunology": -0.10,
    }
    sponsor_risk = {
        "INDUSTRY": 0.45,
        "NIH": -0.45,
        "OTHER": -0.15,
    }

    records: List[dict] = []
    for idx in range(n_trials):
        area = areas[idx % len(areas)]
        nct_id = f"NCT{90000000 + idx:08d}"
        start_year = 2015 + (idx % 12)  # 2015 through 2026
        start_month = rng.randint(1, 12)
        start_day = rng.randint(1, 28)
        start_date = f"{start_year:04d}-{start_month:02d}-{start_day:02d}"

        study_type = "OBSERVATIONAL" if rng.random() < 0.12 else "INTERVENTIONAL"
        if study_type == "OBSERVATIONAL":
            phase = "NOT_APPLICABLE"
        else:
            phase = rng.choices(phases, weights=phase_weights, k=1)[0]

        sponsor_class = rng.choices(sponsor_classes, weights=sponsor_weights, k=1)[0]
        sponsor_name = rng.choice(sponsors_by_class[sponsor_class])

        # Correlate enrollment and site count with phase for realistic trial geometry
        if phase in {"PHASE1", "PHASE1/PHASE2"}:
            enrollment_count = rng.randint(18, 110)
            num_sites = rng.choices([1, 2, 3], weights=[0.50, 0.35, 0.15], k=1)[0]
        elif phase in {"PHASE2", "PHASE2/PHASE3"}:
            enrollment_count = rng.randint(40, 260)
            num_sites = rng.choices([1, 2, 3, 4], weights=[0.25, 0.35, 0.25, 0.15], k=1)[0]
        elif phase in {"PHASE3", "PHASE4"}:
            enrollment_count = rng.randint(140, 950)
            num_sites = rng.choices([2, 3, 4, 5], weights=[0.15, 0.30, 0.35, 0.20], k=1)[0]
        else:
            enrollment_count = rng.randint(50, 500)
            num_sites = rng.choices([1, 2, 3], weights=[0.35, 0.40, 0.25], k=1)[0]

        cond_pool = area_conditions[area]
        num_conditions = rng.randint(1, min(3, len(cond_pool)))
        conditions = rng.sample(cond_pool, k=num_conditions)

        int_pool = area_interventions[area]
        num_interventions = rng.randint(1, min(3, len(int_pool)))
        chosen_ints = rng.sample(int_pool, k=num_interventions)
        interventions = [
            {"intervention_type": itype, "intervention_name": iname}
            for itype, iname in chosen_ints
        ]

        # Ensure strong NC/RTP site presence (~55% of trials have at least one NC site)
        include_nc = (idx % 2 == 0) or (rng.random() < 0.35)
        selected_sites = []
        if include_nc:
            nc_pick = rng.choice(nc_facilities)
            selected_sites.append(nc_pick)
            remaining = num_sites - 1
            if remaining > 0:
                combined_pool = [s for s in (nc_facilities + national_facilities) if s != nc_pick]
                selected_sites.extend(rng.sample(combined_pool, k=min(remaining, len(combined_pool))))
        else:
            selected_sites.extend(rng.sample(national_facilities, k=min(num_sites, len(national_facilities))))

        locations = [
            {
                "facility": fac,
                "city": city,
                "state": state,
                "country": country,
                "latitude": lat,
                "longitude": lon,
            }
            for fac, city, state, country, lat, lon in selected_sites
        ]

        # Pre-launch termination risk logit so offline ML learns authentic protocol signals
        logit = -1.15
        logit += phase_risk.get(phase, 0.0)
        logit += area_risk.get(area, 0.0)
        logit += sponsor_risk.get(sponsor_class, 0.0)
        if enrollment_count < 60:
            logit += 1.05
        elif enrollment_count < 150:
            logit += 0.25
        elif enrollment_count >= 350:
            logit -= 0.85
        if len(locations) == 1:
            logit += 0.70
        elif len(locations) >= 3:
            logit -= 0.60
        if num_interventions >= 3:
            logit += 0.25
        if include_nc:
            logit -= 0.20

        prob_terminated = 1.0 / (1.0 + math.exp(-logit))

        # Active trials concentrated in recent years while guaranteeing resolved rows across phases/areas
        is_active = start_year >= 2025 or (start_year >= 2023 and rng.random() < 0.45)
        if is_active:
            overall_status = "RECRUITING" if rng.random() < 0.68 else "ACTIVE_NOT_RECRUITING"
            completion_date = None
            has_results = 0
        else:
            if rng.random() < prob_terminated:
                overall_status = "TERMINATED" if rng.random() < 0.75 else "WITHDRAWN"
            else:
                overall_status = "COMPLETED"
            duration_years = rng.randint(1, 4)
            comp_year = min(2026, start_year + duration_years)
            comp_month = rng.randint(1, 12)
            comp_day = rng.randint(1, 28)
            completion_date = f"{comp_year:04d}-{comp_month:02d}-{comp_day:02d}"
            has_results = 1 if (overall_status == "COMPLETED" and rng.random() < 0.65) or rng.random() < 0.2 else 0

        primary_cond = conditions[0]
        primary_drug = interventions[0]["intervention_name"]
        brief_title = (
            f"{phase.replace('_', ' ').title()} Evaluation of {primary_drug} "
            f"in Patients With {primary_cond}"
        )

        records.append(
            {
                "nct_id": nct_id,
                "therapeutic_area": area,
                "brief_title": brief_title,
                "overall_status": overall_status,
                "phase": phase,
                "study_type": study_type,
                "enrollment_count": enrollment_count,
                "sponsor_name": sponsor_name,
                "sponsor_class": sponsor_class,
                "start_date": start_date,
                "start_year": start_year,
                "completion_date": completion_date,
                "has_results": has_results,
                "conditions": conditions,
                "interventions": interventions,
                "locations": locations,
            }
        )

    return records


def ingest(
    db_path: Path = DEFAULT_DB_PATH,
    use_seed_only: bool = False,
    max_per_area: int = 500,
) -> Dict[str, int]:
    """Ingest live ClinicalTrials.gov v2 studies into SQLite, falling back to seed records on failure."""
    target_db = Path(db_path)
    init_db(target_db)

    records: List[dict] = []
    if not use_seed_only:
        seen_nct = set()
        try:
            for area, query_cond in THERAPEUTIC_AREAS.items():
                raw_studies = fetch_studies(query_cond, max_records=max_per_area)
                for raw in raw_studies:
                    parsed = parse_study(raw, area)
                    if parsed and parsed["nct_id"] not in seen_nct:
                        seen_nct.add(parsed["nct_id"])
                        records.append(parsed)
        except Exception:
            records = []

    if use_seed_only or not records:
        records = generate_seed_records()

    return upsert_trials(target_db, records)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest ClinicalTrials.gov v2 studies into normalized SQLite storage."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Path to SQLite database file (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--seed",
        action="store_true",
        help="Use deterministic offline seed records instead of querying ClinicalTrials.gov.",
    )
    parser.add_argument(
        "--max-per-area",
        type=int,
        default=500,
        help="Maximum live studies to fetch per therapeutic area (default: 500).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    summary = ingest(
        db_path=args.db,
        use_seed_only=args.seed,
        max_per_area=args.max_per_area,
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
