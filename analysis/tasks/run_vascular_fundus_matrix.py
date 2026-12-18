"""Build lab-only vascular and retinal scalar targets, emitting aggregates only."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from run_chemistry_body_matrix import CURRENT, fingerprint, variants_for
from run_non_cbc_matrix import (
    BASE,
    NAMESPACE,
    PERSON,
    ROOT,
    V1,
    V2,
    assessed,
    legacy_modules,
    safe_failure,
    spec_for,
    v1_demographics,
)

MEASUREMENTS = {
    "fundus": "fundus/10k/fundus.parquet",
    "vascular": "vascular/10k/vascular.parquet",
    "carotid": "carotid_ultrasound/10k/carotid_us.parquet",
}
SOURCE_ERRORS = (OSError, KeyError, TypeError, ValueError, ImportError)
KEYS = [PERSON, "stage"]
CAPTURE_KEY = [*KEYS, "observed", "array_index"]
SIDES = ("left", "right")


@dataclass(frozen=True)
class Endpoint:
    family: str
    fields: tuple[str, str]
    low: float
    high: float
    unit: str
    longitudinal: bool
    operation: str = "mean"


ENDPOINTS = {
    "fundus_artery_average_width": Endpoint(
        "fundus", ("artery_average_width_left", "artery_average_width_right"),
        0, 100000, "AutoMorph pixels", True,
    ),
    "fundus_artery_fractal_dimension": Endpoint(
        "fundus", ("artery_fractal_dimension_left", "artery_fractal_dimension_right"),
        1, 2, "unitless", True,
    ),
    "fundus_artery_tortuosity_density": Endpoint(
        "fundus", ("artery_tortuosity_density_left", "artery_tortuosity_density_right"),
        0, 2, "1/pixels", True,
    ),
    "fundus_artery_vessel_density": Endpoint(
        "fundus", ("artery_vessel_density_left", "artery_vessel_density_right"),
        0, 1, "ratio", True,
    ),
    "fundus_vein_average_width": Endpoint(
        "fundus", ("vein_average_width_left", "vein_average_width_right"),
        0, 100000, "AutoMorph pixels", True,
    ),
    "fundus_vein_tortuosity_density": Endpoint(
        "fundus", ("vein_tortuosity_density_left", "vein_tortuosity_density_right"),
        0, 2, "1/pixels", True,
    ),
    "minimum_bilateral_abi": Endpoint(
        "vascular", ("l_abi", "r_abi"), 0, 3, "ratio", True, "minimum",
    ),
    "mean_ankle_pressure": Endpoint(
        "vascular", ("l_ankle_pressure", "r_ankle_pressure"), 70, 250, "mmHg", True,
    ),
    "thigh_ankle_pwv": Endpoint(
        "vascular", ("from_l_thigh_to_l_ankle_pwv", "from_r_thigh_to_r_ankle_pwv"),
        1, 20, "m/s", False,
    ),
    "cimt": Endpoint(
        "carotid", ("imt_left", "imt_right"), 0.3, 3.0, "mm", False,
    ),
}


def collapse_dated(data, mask):
    """Retain participant visits only when every eligible capture is identifiable."""
    eligible = data.loc[mask, CAPTURE_KEY + ["value"]].copy()
    valid_key = eligible["observed"].notna() & eligible["array_index"].notna()
    dated = eligible.loc[valid_key].drop_duplicates()
    ambiguous = dated.duplicated(subset=CAPTURE_KEY, keep=False)
    invalid = pd.concat([eligible.loc[~valid_key, KEYS], dated.loc[ambiguous, KEYS]]).drop_duplicates()
    visits = dated.groupby(KEYS, as_index=False).agg(
        value=("value", "mean"), first=("observed", "min"), last=("observed", "max"),
    )
    return visits, invalid, len(eligible)


def without_invalid(visits, invalid):
    joined = visits.merge(invalid.assign(invalid_capture=True), on=KEYS, how="left", validate="one_to_one")
    return joined.loc[joined["invalid_capture"].isna(), KEYS + ["value", "first", "last"]]


def fundus_visits(data, endpoint):
    eyes, invalid_groups, counts = [], [], {}
    for side, field in zip(SIDES, endpoint.fields):
        quality = pd.to_numeric(data[f"fundus_image_quality_prediction_{side}"], errors="coerce")
        view = data[f"image_view_type_{side}"].astype("string").str.strip().str.lower()
        # The earlier 10K coding inventory verifies 0=Good and named central view.
        within = data[field].between(endpoint.low, endpoint.high)
        mask = quality.eq(0) & view.eq("central").fillna(False) & within
        eye, invalid, counts[side] = collapse_dated(data.assign(value=data[field]), mask)
        eyes.append(eye)
        invalid_groups.append(invalid)

    joined = eyes[0].merge(eyes[1], on=KEYS, validate="one_to_one", suffixes=("_left", "_right"))
    visits = joined[KEYS].assign(
        value=joined[["value_left", "value_right"]].mean(axis=1),
        first=joined["first_left"].where(joined["first_left"].le(joined["first_right"]), joined["first_right"]),
        last=joined["last_left"].where(joined["last_left"].ge(joined["last_right"]), joined["last_right"]),
    )
    invalid = pd.concat(invalid_groups).drop_duplicates()
    return without_invalid(visits, invalid), {
        "valid_range_good_central_capture_rows_by_eye": {side: int(n) for side, n in counts.items()},
        "ambiguous_or_undated_eligible_participant_visits": int(len(invalid)),
        "bilateral_participant_visits_before_timing_exclusions": int(len(visits)),
    }


def proxy_visits(data, endpoint):
    """Explicitly non-equivalent, range-guarded bilateral variants."""
    sides = data[list(endpoint.fields)]
    mask = sides.apply(lambda values: values.between(endpoint.low, endpoint.high)).all(axis=1)
    value = sides.min(axis=1, skipna=False) if endpoint.operation == "minimum" else sides.mean(axis=1, skipna=False)
    visits, invalid, count = collapse_dated(data.assign(value=value), mask)
    return without_invalid(visits, invalid), {
        "both_sides_in_range_rows": int(count),
        "ambiguous_or_undated_eligible_participant_visits": int(len(invalid)),
    }


def visit_table(path, endpoint, qt):
    timestamp_field = qt.pheno_collection_column(path, None)
    fields = [*endpoint.fields, timestamp_field, "array_index"]
    if endpoint.family == "fundus":
        fields.extend(f"{prefix}_{side}"
                      for prefix in ("fundus_image_quality_prediction", "image_view_type") for side in SIDES)
    data = qt.read_pheno(path, fields)
    stages = (V1, V2) if endpoint.longitudinal else (V1,)
    data = data.loc[data["stage"].isin(stages)].copy()
    data["observed"] = qt.timestamp(data[timestamp_field])
    numeric = list(endpoint.fields)
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data[numeric] = data[numeric].where(np.isfinite(data[numeric]))
    visits, qc = fundus_visits(data, endpoint) if endpoint.family == "fundus" else proxy_visits(data, endpoint)
    qc["source_rows_in_requested_stages"] = int(len(data))
    qc["dated_visit_targets"] = {stage: int(visits["stage"].eq(stage).sum()) for stage in stages}
    return visits, timestamp_field, qc


def variant_ids(endpoint):
    base = ("same_visit_v1", "v1_to_v2") if endpoint.longitudinal else ("same_visit_v1",)
    suffix = {"fundus": "_bilateral_automorph", "vascular": "_range_only_no_device_qc",
              "carotid": "_bilateral_export_no_imt_mean"}[endpoint.family]
    return tuple(name + suffix for name in base)


def endpoint_definition(endpoint):
    action = "mean" if endpoint.operation == "mean" else "minimum"
    detail = {
        "fundus": "Keep good central AutoMorph captures; mean recaptures within eye, then equal-weight bilateral mean",
        "vascular": f"Both sides in range; row-wise bilateral {action}, then participant-stage mean; device failure QC unavailable",
        "carotid": "Both measured sides in range; row-wise bilateral mean; no verified correspondence to imt_mean",
    }[endpoint.family]
    return f"{detail}. Accepted values {endpoint.low:g}–{endpoint.high:g} {endpoint.unit}."


def assess_endpoint(task, endpoint, path, demo, bmi_time, qt, preflight, draws):
    visits, time_field, qc = visit_table(path, endpoint, qt)
    same, later = variants_for(visits, demo, BASE, time_field, bmi_time, qt)
    frames = (same, later) if endpoint.longitudinal else (same,)
    results = []
    for position, (variant, frame) in enumerate(zip(variant_ids(endpoint), frames)):
        history = position == 1
        horizon = "V1 to V2 forecast" if history else "V1 contemporaneous recovery"
        policy = (
            "All timed baseline captures within 30 days of V1 anchor and strictly earlier than first V2 target; no V2 features."
            if history else "V1 base information and all target captures aligned within 30 days of the unique V1 event."
        )
        source_route = f"{MEASUREMENTS[endpoint.family]}:{','.join(endpoint.fields)}"
        spec = spec_for(task, variant, endpoint_definition(endpoint), source_route, horizon,
                        relation="variant", history=history, time_policy=policy)
        try:
            results.append(assessed(frame, spec, preflight, draws, cohort_qc=qc,
                                    source_time_column=time_field,
                                    label_binding="historical_schema_candidate_not_author_bound"
                                    if endpoint.family == "fundus" else "explicit_proxy"))
        except SOURCE_ERRORS as error:
            results.append(safe_failure(task, variant, error))
    return results


def run(root, pilot, tasks, preflight, draws, allow_range_only_proxies):
    qt, _, _ = legacy_modules(pilot)
    demographics_paths = {key: root / path for key, path in CURRENT.items()}
    fingerprints, snapshots, results = {}, {}, []
    demographics = None
    for task, endpoint in ENDPOINTS.items():
        if tasks and task not in tasks:
            continue
        variants = variant_ids(endpoint)
        if endpoint.family != "fundus" and not allow_range_only_proxies:
            reason = {
                "vascular": "Piera failure/warning QC not available in archived Pheno export; verify device flags before any card-aligned run.",
                "carotid": "Published imt_mean and fit/side definition not bound to the archived left/right fields.",
            }[endpoint.family]
            results.extend({"task_id": task, "variant_id": variant, "status": "original_contract_unresolved",
                            "reason": reason} for variant in variants)
            continue
        path = root / MEASUREMENTS[endpoint.family]
        required = {path, *demographics_paths.values()}
        available = {candidate for candidate in required
                     if fingerprint(candidate, qt, fingerprints, snapshots)}
        if available != required:
            missing = sorted(str(candidate) for candidate in required - available)
            results.extend({"task_id": task, "variant_id": variant, "status": "source_or_contract_unavailable",
                            "required_source_unavailable": missing} for variant in variants)
            continue
        try:
            if demographics is None:
                demographics = v1_demographics(demographics_paths, qt)
            demo, bmi_time = demographics
            results.extend(assess_endpoint(task, endpoint, path, demo, bmi_time, qt, preflight, draws))
        except SOURCE_ERRORS as error:
            results.extend(safe_failure(task, variant, error) for variant in variants)

    for path, before in snapshots.items():
        stat = path.stat()
        if before != (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino):
            raise ValueError("Protected input changed during the run.")
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "aggregate_only": True,
        "source_scope": "Historically documented Pheno 10K candidate routes; official cohort/split not supplied.",
        "split_namespace": NAMESPACE,
        "sources": {str(path): value for path, value in fingerprints.items()},
        "status_counts": dict(Counter(row["status"] for row in results)),
        "tasks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=sorted(ENDPOINTS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--allow-range-only-proxies", action="store_true",
                        help="Explicit exploratory scope for three vascular outcomes and CIMT with incomplete QC/source equivalence.")
    args = parser.parse_args()
    try:
        result = run(args.pheno_root, args.pilot_dir, args.task, args.preflight, args.draws,
                     args.allow_range_only_proxies)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except SOURCE_ERRORS:
        parser.error("Protected source or evaluation contract failed; no individuals emitted.")


if __name__ == "__main__":
    main()
