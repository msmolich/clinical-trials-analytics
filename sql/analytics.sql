-- name: phase_attrition_by_sponsor
WITH resolved_trials AS (
    SELECT
        phase,
        sponsor_class,
        overall_status
    FROM trials
    WHERE overall_status IN ('COMPLETED', 'TERMINATED', 'WITHDRAWN')
)
SELECT
    phase,
    sponsor_class,
    COUNT(*) AS total_resolved,
    SUM(CASE WHEN overall_status = 'COMPLETED' THEN 1 ELSE 0 END) AS completed_count,
    SUM(CASE WHEN overall_status IN ('TERMINATED', 'WITHDRAWN') THEN 1 ELSE 0 END) AS terminated_count,
    ROUND(
        100.0 * SUM(CASE WHEN overall_status IN ('TERMINATED', 'WITHDRAWN') THEN 1 ELSE 0 END)
        / NULLIF(COUNT(*), 0),
        2
    ) AS termination_rate_pct
FROM resolved_trials
GROUP BY phase, sponsor_class
ORDER BY phase ASC, termination_rate_pct DESC, sponsor_class ASC;

-- name: top_sponsors_by_area
WITH sponsor_stats AS (
    SELECT
        therapeutic_area,
        sponsor_name,
        MAX(sponsor_class) AS sponsor_class,
        COUNT(*) AS trial_count,
        COALESCE(SUM(COALESCE(enrollment_count, 0)), 0) AS total_enrollment,
        ROUND(AVG(enrollment_count), 1) AS avg_enrollment
    FROM trials
    GROUP BY therapeutic_area, sponsor_name
),
ranked_sponsors AS (
    SELECT
        therapeutic_area,
        sponsor_name,
        sponsor_class,
        trial_count,
        total_enrollment,
        avg_enrollment,
        DENSE_RANK() OVER (
            PARTITION BY therapeutic_area
            ORDER BY trial_count DESC, total_enrollment DESC
        ) AS area_rank
    FROM sponsor_stats
)
SELECT
    therapeutic_area,
    sponsor_name,
    sponsor_class,
    trial_count,
    total_enrollment,
    avg_enrollment,
    area_rank
FROM ranked_sponsors
WHERE area_rank <= 5
ORDER BY therapeutic_area ASC, area_rank ASC, sponsor_name ASC;

-- name: enrollment_trends_rolling
WITH yearly_stats AS (
    SELECT
        start_year,
        COUNT(*) AS trial_count,
        COALESCE(SUM(COALESCE(enrollment_count, 0)), 0) AS total_enrollment,
        ROUND(AVG(enrollment_count), 1) AS avg_enrollment
    FROM trials
    WHERE start_year BETWEEN 2015 AND 2026
    GROUP BY start_year
)
SELECT
    start_year,
    trial_count,
    total_enrollment,
    avg_enrollment,
    ROUND(
        AVG(avg_enrollment) OVER (
            ORDER BY start_year
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        1
    ) AS rolling_3yr_avg_enrollment
FROM yearly_stats
ORDER BY start_year ASC;

-- name: nc_rtp_site_leaderboard
WITH normalized_nc_sites AS (
    SELECT
        t.nct_id,
        t.overall_status,
        t.enrollment_count,
        CASE
            WHEN l.facility IS NULL OR TRIM(l.facility) = '' THEN 'Unspecified Facility'
            WHEN LOWER(l.facility) LIKE 'for additional information%'
              OR LOWER(l.facility) LIKE '%contact 1-877%'
              OR LENGTH(TRIM(l.facility)) > 100
                THEN 'Sponsor-Redacted Site (Contact Sponsor)'
            ELSE TRIM(l.facility)
        END AS facility,
        COALESCE(NULLIF(TRIM(l.city), ''), 'Unspecified City') AS city,
        l.latitude,
        l.longitude
    FROM trials AS t
    INNER JOIN trial_locations AS l
        ON l.nct_id = t.nct_id
    WHERE LOWER(COALESCE(l.state, '')) IN ('north carolina', 'nc')
)
SELECT
    facility,
    city,
    'North Carolina' AS state,
    COUNT(DISTINCT nct_id) AS total_trials,
    SUM(CASE WHEN overall_status = 'RECRUITING' THEN 1 ELSE 0 END) AS recruiting_trials,
    COALESCE(SUM(COALESCE(enrollment_count, 0)), 0) AS total_enrollment,
    ROUND(AVG(latitude), 4) AS latitude,
    ROUND(AVG(longitude), 4) AS longitude
FROM normalized_nc_sites
GROUP BY facility, city
ORDER BY total_trials DESC, recruiting_trials DESC, total_enrollment DESC, facility ASC;

-- name: ml_training_dataset
WITH site_agg AS (
    SELECT
        nct_id,
        COUNT(*) AS num_sites,
        MAX(CASE WHEN LOWER(COALESCE(state, '')) IN ('north carolina', 'nc') THEN 1 ELSE 0 END) AS has_nc_site
    FROM trial_locations
    GROUP BY nct_id
),
intervention_agg AS (
    SELECT
        nct_id,
        COUNT(*) AS num_interventions
    FROM trial_interventions
    GROUP BY nct_id
),
condition_agg AS (
    SELECT
        nct_id,
        COUNT(*) AS num_conditions
    FROM trial_conditions
    GROUP BY nct_id
)
SELECT
    t.nct_id,
    t.therapeutic_area,
    t.phase,
    t.study_type,
    t.sponsor_class,
    t.enrollment_count,
    t.start_year,
    COALESCE(s.num_sites, 0) AS num_sites,
    COALESCE(s.has_nc_site, 0) AS has_nc_site,
    COALESCE(i.num_interventions, 0) AS num_interventions,
    COALESCE(c.num_conditions, 0) AS num_conditions,
    CASE
        WHEN t.overall_status = 'COMPLETED' THEN 0
        ELSE 1
    END AS target
FROM trials AS t
LEFT JOIN site_agg AS s ON s.nct_id = t.nct_id
LEFT JOIN intervention_agg AS i ON i.nct_id = t.nct_id
LEFT JOIN condition_agg AS c ON c.nct_id = t.nct_id
WHERE t.overall_status IN ('COMPLETED', 'TERMINATED', 'WITHDRAWN')
ORDER BY t.nct_id ASC;
