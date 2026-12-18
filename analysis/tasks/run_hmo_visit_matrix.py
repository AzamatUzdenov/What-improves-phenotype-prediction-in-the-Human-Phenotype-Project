"""Score documented HMO alternatives on protected Weizmann data; export aggregates."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from run_chemistry_body_matrix import CURRENT, fingerprint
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

BLOOD = "blood_tests/10k/blood_tests.parquet"
DICTIONARY = "blood_tests/10k/16-blood_tests_data_dictionary.csv"
SOURCE_ERRORS = (OSError, KeyError, TypeError, ValueError, ImportError)
V1_VARIANT = "hmo_v1_recovery_nearest_30d"
V2_VARIANT = "hmo_v1_to_v2_same_provider_nearest_30d"
WINDOW = pd.Timedelta(days=30)
DATE = "collection_date"
PROVIDER = "hmo"
REJECTED_PROVIDER_CODES = {"", "unknown", "other", "none", "n/a", "na", "null", "nan", "wis", "wix"}


@dataclass(frozen=True)
class Endpoint:
    field: str
    low: float
    high: float
    unit: str
    name: str


ENDPOINTS = {
    "alt": Endpoint("bt__alt_float_value", 1, 1000, "U/L", "Alanine aminotransferase"),
    "urate": Endpoint("bt__urate_float_value", .5, 20, "mg/dL", "Serum urate"),
    "ferritin": Endpoint("bt__ferritin_float_value", 1, 5000, "ng/mL", "Ferritin"),
    "ldl": Endpoint("bt__ldl_cholesterol_float_value", 20, 500, "mg/dL", "LDL cholesterol"),
    "non_hdl": Endpoint("bt__non_hdl_cholesterol_float_value", 20, 1000, "mg/dL", "Non-HDL cholesterol"),
    "tg": Endpoint("bt__triglycerides_float_value", 20, 1500, "mg/dL", "Triglycerides"),
    "tsh": Endpoint("bt__tsh_float_value", 0.001, 500, "mIU/L", "TSH"),
    "vitamin_d": Endpoint("bt__vitamin_d_float_value", 3, 200, "ng/mL", "Vitamin D"),
    "albumin": Endpoint("bt__albumin_float_value", 1, 7, "g/dL", "Blood albumin"),
}
UNCLASSIFIED_GLUCOSE = Endpoint("bt__glucose_float_value", 40, 400, "mg/dL", "Glucose (fasting status unverified)")


def read_dictionary(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        key = row["tabular_field_name"].strip()
        if key in result:
            raise ValueError("Measurement dictionary has duplicate field definitions.")
        result[key] = row
    return result


def same_export(row):
    return row.get("relative_location", "").strip() == Path(BLOOD).name


def source_is_documented(dictionary, schema):
    provider = dictionary.get(PROVIDER, {})
    date = dictionary.get(DATE, {})
    provider_description = provider.get("description_string", "").strip().casefold()
    return (
        {PROVIDER, DATE, PERSON, "cohort", "research_stage"}.issubset(schema)
        and same_export(provider)
        and provider.get("value_type", "").strip().casefold().startswith("categorical")
        and re.search(r"\bone of (?:4|four)\b", provider_description) is not None
        and "hmo" in provider_description
        and same_export(date)
        and date.get("description_string", "").strip().casefold() == "collection date"
    )


def documented_units(endpoint, dictionary, schema):
    row = dictionary.get(endpoint.field, {})
    return (
        endpoint.field in schema and same_export(row)
        and row.get("value_type", "").strip().casefold() == "continuous"
        and row.get("units", "").strip().casefold() == endpoint.unit.casefold()
    )


def local_days(values, qt):
    return qt.timestamp(values).dt.tz_convert("Asia/Jerusalem").dt.tz_localize(None).dt.normalize()


def visit_anchors(path, qt):
    rows = qt.read_pheno(path, ["research_stage_date"])
    rows = rows.loc[rows["stage"].isin([V1, V2]), [PERSON, "stage", "research_stage_date"]].copy()
    rows["visit_day"] = local_days(rows["research_stage_date"], qt)
    keys = [PERSON, "stage"]
    rows = rows[keys + ["visit_day"]].dropna().drop_duplicates()
    return rows.loc[~rows.duplicated(keys, keep=False)]


def read_labs(path, fields, qt):
    rows = qt.read_pheno(path, [DATE, PROVIDER, *fields])
    labels = rows[PROVIDER].astype("string").str.strip().str.casefold()
    allowed = labels.notna() & ~labels.isin(REJECTED_PROVIDER_CODES)
    allowed &= ~labels.str.contains("weizmann", regex=False, na=False)
    labs = rows.loc[allowed].copy().rename(columns={PROVIDER: "provider"})
    labs["provider"] = labels[allowed]
    # Documented categories are used for source eligibility, not as predictors.
    # Opaque codes are not assigned provider names.
    if not 1 <= labs["provider"].nunique() <= 4:
        raise ValueError("Observed source labels do not support the documented four-provider field.")
    labs["lab_day"] = local_days(labs[DATE], qt)
    return labs


def attach_nearest(labs, anchor, endpoint, qualifier):
    values = pd.to_numeric(labs[endpoint.field], errors="coerce")
    valid = values.between(endpoint.low, endpoint.high) & labs["lab_day"].notna()
    if qualifier in labs.columns:
        flag = labs[qualifier].astype("string").str.strip()
        valid &= flag.isna() | flag.eq("")
    rows = labs.loc[valid, [PERSON, "lab_day", "provider"]].assign(value=values[valid]).drop_duplicates()
    rows = rows.merge(anchor, on=PERSON, validate="many_to_many")
    rows["distance"] = (rows["lab_day"] - rows["visit_day"]).abs()
    rows = rows.loc[rows["distance"].le(WINDOW)]
    keys = [PERSON, "stage"]
    closest = rows["distance"].eq(rows.groupby(keys)["distance"].transform("min"))
    nearest = rows.loc[closest]
    return nearest.loc[~nearest.duplicated(keys, keep=False)]


def datasets(visits, demo, qt):
    prior = visits.loc[visits["stage"].eq(V1)].rename(
        columns={"value": "prior", "lab_day": "history_time", "visit_day": "prior_visit", "provider": "prior_provider"},
    )
    current = prior.rename(columns={"prior": "target"}).merge(
        demo, on=PERSON, how="left", validate="one_to_one",
    )
    anchor_day = local_days(current["anchor"], qt)
    current.loc[~anchor_day.eq(current["prior_visit"]), BASE] = np.nan

    follow = visits.loc[visits["stage"].eq(V2)].rename(
        columns={"value": "target", "lab_day": "target_time"},
    )
    follow = follow.merge(demo, on=PERSON, how="left", validate="one_to_one")
    follow = follow.merge(prior[[PERSON, "prior", "history_time", "prior_provider", "prior_visit"]],
                          on=PERSON, how="left", validate="one_to_one")
    anchor_day = local_days(follow["anchor"], qt)
    bmi_day = local_days(follow["bmi_time"], qt)
    cutoff = anchor_day + WINDOW
    ordered_windows = (follow["visit_day"] - anchor_day).gt(2 * WINDOW)
    usable_base = ordered_windows & cutoff.lt(follow["target_time"]) & bmi_day.le(cutoff)
    follow.loc[~usable_base, BASE] = np.nan
    same_provider = follow["prior_provider"].eq(follow["provider"]).fillna(False)
    usable_history = (
        usable_base & same_provider & follow["prior_visit"].eq(anchor_day)
        & follow["history_time"].le(cutoff) & follow["history_time"].lt(follow["target_time"])
    )
    follow.loc[~usable_history, "prior"] = np.nan
    qc = {
        "v1_unique_nearest_labels": int(len(current)),
        "v2_unique_nearest_labels": int(len(follow)),
        "v2_same_provider_ordered_history_candidates": int(usable_history.sum()),
    }
    return current, follow, qc


def evaluate_one(task, endpoint, labs, anchors, demo, qt, preflight, draws):
    qualifier = endpoint.field.replace("_float_value", "_categorical_value")
    visits = attach_nearest(labs, anchors, endpoint, qualifier)
    current, follow, qc = datasets(visits, demo, qt)
    definition = (
        f"{endpoint.name} from the HMO export, {endpoint.low:g}–{endpoint.high:g} {endpoint.unit}; "
        "one distinct nearest source result within ±30 local days of one HPP visit."
    )
    tests = (
        (V1_VARIANT, current, "V1 contemporaneous recovery", False,
         "Age, sex and BMI available within the first-visit window; no prospective claim."),
        (V2_VARIANT, follow, "Forecast after first-visit window, second-visit HMO target", True,
         "Disjoint first and second visit windows; V1 BMI and prior value available by V1+30 days; "
         "target day strictly later; only same-provider histories."),
    )
    results = []
    for variant, frame, horizon, history, timing in tests:
        public_task = "fpg" if task == "hmo_glucose" else task
        spec = spec_for(public_task, variant, definition, f"{BLOOD}:{endpoint.field}",
                        horizon, relation="variant", history=history, time_policy=timing)
        spec["task_id"] = task
        spec["source_release"] = "10K HMO export with its live release-matched blood-tests dictionary"
        if task == "hmo_glucose":
            spec["reference_track"] = "Related catalog task fpg; HMO fasting status is unverified."
        try:
            results.append(assessed(frame, spec, preflight, draws, cohort_qc=qc,
                                    interpretation="HMO cohort and assay variant; no official benchmark cohort or split",
                                    categorical_qualifier_if_present_excluded=qualifier in labs.columns))
        except SOURCE_ERRORS as error:
            results.append(safe_failure(task, variant, error))
    return results


def unavailable(task, reason):
    return [{"task_id": task, "variant_id": variant, "status": "source_or_contract_unavailable",
             "reason": reason} for variant in (V1_VARIANT, V2_VARIANT)]


def run(root, pilot, requested, with_glucose, preflight, draws):
    selected = {**ENDPOINTS, **({"hmo_glucose": UNCLASSIFIED_GLUCOSE} if with_glucose else {})}
    if requested:
        selected = {task: ep for task, ep in selected.items() if task in requested}
    qt, _, _ = legacy_modules(pilot)
    paths = {name: root / path for name, path in CURRENT.items()}
    table, dictionary_path = root / BLOOD, root / DICTIONARY
    fingerprints, snapshots = {}, {}
    required = {table, dictionary_path, *paths.values()}
    available = {path for path in required if fingerprint(path, qt, fingerprints, snapshots)}
    results = []
    if available != required:
        results = [entry for task in selected for entry in unavailable(task, "Required source or unit dictionary is absent.")]
    else:
        schema = set(pq.read_schema(table).names)
        dictionary = read_dictionary(dictionary_path)
        if not source_is_documented(dictionary, schema):
            results = [entry for task in selected for entry in unavailable(task, "HMO source or collection date not bound in live dictionary.")]
        else:
            eligible = {task: endpoint for task, endpoint in selected.items()
                        if documented_units(endpoint, dictionary, schema)}
            results = [entry for task in selected if task not in eligible
                       for entry in unavailable(task, "Numeric field or matching live documented units unavailable.")]
            if eligible:
                fields = []
                for endpoint in eligible.values():
                    fields.append(endpoint.field)
                    qualifier = endpoint.field.replace("_float_value", "_categorical_value")
                    if qualifier in schema:
                        fields.append(qualifier)
                try:
                    labs = read_labs(table, fields, qt)
                    anchors = visit_anchors(paths["events"], qt)
                    demo, _ = v1_demographics(paths, qt)
                except SOURCE_ERRORS:
                    results.extend(entry for task in eligible for entry in unavailable(
                        task, "HMO provider, measurement date or visit contract failed."))
                else:
                    for task, endpoint in eligible.items():
                        try:
                            results.extend(evaluate_one(task, endpoint, labs, anchors, demo, qt, preflight, draws))
                        except SOURCE_ERRORS as error:
                            results.extend(safe_failure(task, variant, error) for variant in (V1_VARIANT, V2_VARIANT))

    for path, before in snapshots.items():
        stat = path.stat()
        if before != (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino):
            raise ValueError("Protected source changed during execution.")
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "split_namespace": NAMESPACE,
        "scope": "HMO variants, not original Weizmann clinical blood tests; aggregate output only.",
        "aggregate_only": True,
        "sources": {str(path): value for path, value in fingerprints.items()},
        "status_counts": dict(Counter(result["status"] for result in results)),
        "tasks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=sorted([*ENDPOINTS, "hmo_glucose"]))
    parser.add_argument("--include-glucose", action="store_true", help="Supplemental HMO glucose with fasting status unverified.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if args.task and "hmo_glucose" in args.task and not args.include_glucose:
        parser.error("The supplemental meal-status-unverified glucose endpoint requires --include-glucose.")
    try:
        result = run(args.pheno_root, args.pilot_dir, args.task, args.include_glucose, args.preflight, args.draws)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except SOURCE_ERRORS:
        parser.error("Protected source or evaluation contract failed; no individuals emitted.")


if __name__ == "__main__":
    main()
