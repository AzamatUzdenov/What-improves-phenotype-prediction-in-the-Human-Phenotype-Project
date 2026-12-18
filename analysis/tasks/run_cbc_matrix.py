"""Weizmann-only adapter. Exports coverage and scores without individual records."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from prepare_independent_hemoglobin import load_csv, trusted_constants
from run_glycemic import PHENO, SOURCE, demographics
from score_matrix import evaluate_task

BASE = ["age", "sex", "bmi"]
PERSON = "participant_id"
BASELINE = "baseline"
FOLLOWUP = "02_00_visit"
NAMESPACE = "phenobench-90-20261202-discovery-v1"
CBC = {
    "hemoglobin": ("hgb", 5, 25, "g/dL"),
    "absolute_basophil_count": ("ba_number", 0, 50, "10^3/µL"),
    "absolute_eosinophil_count": ("eo_number", 0, 50, "10^3/µL"),
    "absolute_lymphocyte_count": ("ly_number", 0, 50, "10^3/µL"),
    "absolute_monocyte_count": ("mo_number", 0, 50, "10^3/µL"),
    "absolute_neutrophil_count": ("ne_number", 0, 50, "10^3/µL"),
    "basophil_percentage": ("ba", 0, 100, "%"),
    "eosinophil_percentage": ("eo", 0, 100, "%"),
    "lymphocyte_percentage": ("ly", 0, 100, "%"),
    "monocyte_percentage": ("mo", 0, 100, "%"),
    "neutrophil_percentage": ("ne", 0, 100, "%"),
    "wbc": ("wbc", 0.1, 100, "10^3/µL"),
}


def sha_file(path):
    hash_state = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hash_state.update(block)
    return hash_state.hexdigest()


def file_state(path):
    file = path.stat()
    return file.st_dev, file.st_ino, file.st_size, file.st_mtime_ns


def visits(raw, column, lower, upper):
    numbers = pd.to_numeric(raw[column], errors="coerce")
    valid = numbers.between(lower, upper) & raw["observed"].notna()
    rows = raw.loc[valid, [PERSON, "stage", "observed"]].assign(value=numbers[valid])
    return rows.drop_duplicates().groupby([PERSON, "stage"]).agg(
        value=("value", "mean"), first=("observed", "min"), last=("observed", "max"),
    ).reset_index()


def build_datasets(sources, demo):
    past = sources.loc[sources["stage"].eq(BASELINE)].rename(
        columns={"value": "previous_value", "last": "history_time"},
    )
    here = past.merge(demo, on=PERSON, how="left", validate="one_to_one")
    baseline_aligned = (here["first"].dt.floor("D") - here["anchor"]).abs().dt.days.le(30)
    here.loc[~baseline_aligned, BASE] = None
    yield "same_visit_v1", here.rename(
        columns={"previous_value": "target", "first": "target_time"},
    )
    future = sources.loc[sources["stage"].eq(FOLLOWUP)].rename(
        columns={"value": "target", "first": "target_time"},
    )
    longitudinal = future[[PERSON, "target", "target_time"]].merge(
        demo, on=PERSON, how="left", validate="one_to_one",
    )
    longitudinal = longitudinal.merge(
        here.loc[baseline_aligned, [PERSON, "previous_value", "history_time"]],
        on=PERSON, how="left", validate="one_to_one",
    )
    date_ok = (longitudinal["anchor"] + pd.Timedelta(days=30)).lt(longitudinal["target_time"])
    longitudinal.loc[~date_ok, BASE] = None
    history_ok = longitudinal["history_time"].lt(longitudinal["target_time"]) & date_ok
    longitudinal.loc[~history_ok, "previous_value"] = None
    longitudinal.loc[~history_ok, "history_time"] = pd.NaT
    yield "v1_to_v2", longitudinal


def run(warehouse, helper, preflight, draws):
    source = warehouse / "cbc.csv"
    paths = {"cbc": source, "stage_helper": helper, **{name: PHENO / SOURCE[name] for name in ("events", "bmi")}}
    initial = {name: file_state(path) for name, path in paths.items()}
    fingerprints = {name: {"sha256": sha_file(path), "bytes": initial[name][2]} for name, path in paths.items()}
    headers = set(pd.read_csv(source, nrows=0).columns)
    kept = [column for column, *_ in CBC.values() if column in headers]
    raw = load_csv(warehouse, "cbc.csv", kept + ["tested_at"], trusted_constants(helper), stage=True)
    raw["observed"] = pd.to_datetime(raw["tested_at"], format="mixed", errors="coerce", utc=True)
    demo = demographics()
    results = []
    for task_id, (column, lower, upper, unit) in CBC.items():
        if column not in headers:
            results.append({"task_id": task_id, "status": "warehouse_field_missing", "field": column})
            continue
        source_visits = visits(raw, column, lower, upper)
        for variant_id, frame in build_datasets(source_visits, demo):
            spec = {
                "task_id": task_id,
                "variant_id": variant_id,
                "kind": "regression",
                "target_definition": f"Participant-stage mean of cbc.{column}, valid {lower} to {upper} {unit}",
                "source_release": "live Weizmann 10K warehouse and Pheno/10k demographic fields",
                "source_route": f"10K/warehouse/cbc.csv:{column}",
                "prediction_horizon": "V1 same visit" if variant_id == "same_visit_v1" else "V1 to V2",
                "relation_to_original": "original_definition",
                "baseline_features": BASE,
                "categorical_features": ["sex"],
                "split_namespace": NAMESPACE,
                "allow_hash_split": True,
            }
            if variant_id == "v1_to_v2":
                spec["history"] = {
                    "features": ["previous_value"],
                    "time_column": "history_time",
                    "target_time_column": "target_time",
                    "carry_column": "previous_value",
                }
            results.append(evaluate_task(frame, spec, preflight=preflight, draws=draws))
    if initial != {name: file_state(path) for name, path in paths.items()}:
        raise RuntimeError("A fingerprinted source changed during the CBC survey.")
    return {
        "run_scope": "12 original CBC endpoints with live HPP data and project-generated split; no official evaluator claims",
        "mode": "eligibility" if preflight else "evaluation",
        "new_namespace_is_not_independent_confirmation": True,
        "aggregates_only": True,
        "sources": fingerprints,
        "tasks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warehouse", required=True, type=Path)
    parser.add_argument("--stage-helper", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to overwrite a prior result.")
    result = run(args.warehouse, args.stage_helper, args.preflight, args.draws)
    pending = args.output.with_suffix(".partial")
    pending.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
