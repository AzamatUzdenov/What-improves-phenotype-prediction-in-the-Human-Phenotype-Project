"""Weizmann adapters for Nightingale NMR, body composition and anthropometry.

Each endpoint yields separate V1 recovery and strict V1→V2 forecast variants.
Both use the common score_matrix contracts and export aggregate evidence only.
Historical source paths and units must still pass the actual SGE preflight.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from run_non_cbc_matrix import (
    BASE,
    NAMESPACE,
    PERSON,
    ROOT,
    V1,
    V2,
    Endpoint,
    assessed,
    legacy_modules,
    safe_failure,
    spec_for,
    v1_demographics,
    visit_table,
)

if NAMESPACE != "phenobench-90-20261202-discovery-v1":
    raise RuntimeError("A different evaluation split was loaded.")

CURRENT = {
    "events": "population/10k/events.parquet",
    "bmi": "anthropometrics/10k/anthropometrics.parquet",
}
FROZEN = {
    "events": "v1.2/events/events.parquet",
    "bmi": "v1.2/anthropometrics/anthropometrics.parquet",
}
MEASUREMENTS = {
    "nmr": "v1.2/nightingale_metabolomics/nightingale_metabolomics.parquet",
    "dxa": "body_composition/10k/body_composition.parquet",
    "anthropometrics": CURRENT["bmi"],
}
ENDPOINTS = {
    "apob": Endpoint("nmr", ("apob",), 0.3, 3.0, "g/L"),
    "hdl_nmr": Endpoint("nmr", ("hdl_c",), 0.1, 5.0, "mmol/L"),
    "ldl_nmr": Endpoint("nmr", ("clinical_ldl_c",), 0.5, 8.0, "mmol/L"),
    "tg_nmr": Endpoint("nmr", ("total_tg",), 0.2, 15.0, "mmol/L"),
    "glyca": Endpoint("nmr", ("glyca",), 0.5, 3.0, "mmol/L"),
    "glycine_nmr": Endpoint("nmr", ("gly",), 0.03, 2.0, "mmol/L"),
    "total_bcaa_nmr": Endpoint("nmr", ("total_bcaa",), 0.05, 2.0, "mmol/L"),
    "lean_body_mass": Endpoint("dxa", ("body_comp_total_lean_mass",), 10000, 150000, "g"),
    "vat": Endpoint("dxa", ("total_scan_vat_mass",), 1.0, 6000.0, "g"),
    "body_weight": Endpoint("anthropometrics", ("weight",), 30, 200, "kg"),
    "waist": Endpoint("anthropometrics", ("waist_circumference",), 50, 200, "cm"),
    "waist_hip_ratio": Endpoint("anthropometrics", ("waist_to_hip_ratio",), 0.5, 1.5, "ratio"),
}
SAME_VISIT = "same_visit_v1"
FORECAST = "v1_to_v2"
SUPPORTED = (OSError, KeyError, TypeError, ValueError, ImportError)


def within_visit(first, last, anchor):
    days = pd.Timedelta(days=30)
    return (first - anchor).abs().le(days) & (last - anchor).abs().le(days)


def variants_for(visits, demographics, base, timestamp_field, bmi_field, qt):
    prior = visits.loc[visits["stage"].eq(V1), [PERSON, "value", "first", "last"]].rename(
        columns={"value": "prior", "first": "prior_start", "last": "history_time"},
    )
    current = prior.rename(columns={"prior": "target"}).merge(
        demographics, on=PERSON, how="left", validate="one_to_one",
    )
    common_time = within_visit(current["prior_start"], current["history_time"], current["anchor"])
    current.loc[~common_time, base] = np.nan

    next_visit = visits.loc[visits["stage"].eq(V2), [PERSON, "value", "first"]].rename(
        columns={"value": "target", "first": "target_time"},
    )
    next_visit = next_visit.merge(demographics, on=PERSON, how="left", validate="one_to_one")
    next_visit = next_visit.merge(prior, on=PERSON, how="left", validate="one_to_one")
    visit_before = qt.before_followup(next_visit["anchor"], next_visit["target_time"], date_only=True)
    if "bmi" in base:
        date_only = "collection_date" in (timestamp_field, bmi_field)
        visit_before &= qt.before_followup(next_visit["bmi_time"], next_visit["target_time"], date_only=date_only)
    next_visit.loc[~visit_before, base] = np.nan
    history_before = qt.before_followup(
        next_visit["history_time"], next_visit["target_time"],
        date_only=timestamp_field == "collection_date",
    )
    baseline_time = within_visit(next_visit["prior_start"], next_visit["history_time"], next_visit["anchor"])
    next_visit.loc[~(history_before & baseline_time), "prior"] = np.nan
    return current, next_visit


def fingerprint(path, qt, fingerprints, snapshots):
    if path not in fingerprints:
        try:
            fingerprints[path], snapshots[path] = qt.source_fingerprint(path)
        except SUPPORTED as error:
            fingerprints[path] = {"status": "source_unavailable", "error_type": type(error).__name__}
    return path in snapshots


def assess_endpoint(task, endpoint, path, demo, bmi_field, qt, preflight, draws):
    visits, timestamp_field, qc = visit_table(path, endpoint, qt)
    # BMI is derived from weight. Use the same age/sex floor for both weight
    # variants to prevent baseline-weight information entering through BMI.
    base = ["age", "sex"] if task == "body_weight" else list(BASE)
    current, next_visit = variants_for(visits, demo, base, timestamp_field, bmi_field, qt)
    definition = f"Participant-stage mean of {endpoint.fields[0]}, {endpoint.low:g}–{endpoint.high:g} {endpoint.unit}."
    release = "Weizmann Pheno v1.2" if endpoint.family == "nmr" else "Weizmann Pheno current 10K"
    routes = (
        (SAME_VISIT, current, "V1 contemporaneous recovery", False,
         "V1 measurements within 30 days of the unique V1 visit date; baseline fields only."),
        (FORECAST, next_visit, "V1 to V2", True,
         "All V1 input timestamps strictly before first V2 target reading; latest prior reading within the V1 window."),
    )
    results = []
    for variant, frame, horizon, history, window in routes:
        relation = "original_definition" if variant == SAME_VISIT else "variant"
        spec = spec_for(task, variant, definition, str(path) + ":" + endpoint.fields[0],
                        horizon, relation=relation, base=base, history=history, time_policy=window)
        spec["source_release"] = release
        try:
            results.append(assessed(frame, spec, preflight, draws, cohort_qc=qc,
                                    source_time_column=timestamp_field))
        except SUPPORTED as error:
            results.append(safe_failure(task, variant, error))
    return results


def run(root, pilot, requested, *, preflight, draws):
    qt, _, _ = legacy_modules(pilot)
    fingerprints, snapshots = {}, {}
    demographics = {}
    results = []
    for task, endpoint in ENDPOINTS.items():
        if requested and task not in requested:
            continue
        path = root / MEASUREMENTS[endpoint.family]
        mapper = FROZEN if endpoint.family == "nmr" else CURRENT
        paths = {name: root / rel for name, rel in mapper.items()}
        required = {path, *paths.values()}
        found = {entry for entry in required if fingerprint(entry, qt, fingerprints, snapshots)}
        if found != required:
            missing = sorted(str(entry) for entry in required - found)
            results.extend({"task_id": task, "variant_id": variant, "status": "source_or_contract_unavailable",
                            "required_source_unavailable": missing}
                           for variant in (SAME_VISIT, FORECAST))
            continue
        group = tuple(paths.values())
        try:
            if group not in demographics:
                demographics[group] = v1_demographics(paths, qt)
            demo, bmi_field = demographics[group]
            results.extend(assess_endpoint(task, endpoint, path, demo, bmi_field, qt, preflight, draws))
        except SUPPORTED as error:
            results.extend(safe_failure(task, variant, error) for variant in (SAME_VISIT, FORECAST))

    for path, before in snapshots.items():
        observed = path.stat()
        if before != (observed.st_size, observed.st_mtime_ns, observed.st_dev, observed.st_ino):
            raise ValueError("Source snapshot changed during this execution.")

    status_counts = Counter(result["status"] for result in results)
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "scope": "Independent HPP scalar endpoints on the blind project discovery namespace",
        "release_scope": "Historical source candidate requires this run's own preflight; author official split unavailable.",
        "split_namespace": NAMESPACE,
        "aggregate_only": True,
        "sources": {str(path): value for path, value in fingerprints.items()},
        "status_counts": dict(status_counts),
        "tasks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=sorted(ENDPOINTS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    try:
        result = run(args.pheno_root, args.pilot_dir, args.task, preflight=args.preflight, draws=args.draws)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except SUPPORTED:
        parser.error("Laboratory source or score contract failed. No person-level data emitted.")
