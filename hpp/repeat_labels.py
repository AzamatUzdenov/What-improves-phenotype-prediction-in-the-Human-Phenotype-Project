"""Build paired lab labels in memory and score their value per observed reading."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from hpp.scalar import (
    BASE,
    ENDPOINTS,
    NAMESPACE,
    PERSON,
    PHENO,
    ROOT,
    V1,
    legacy_modules,
    measurement_values,
    spec_for,
    v1_demographics,
)
from methods.repeat_labels import evaluate_repeat_labels

PRESSURE = {
    "sbp": ENDPOINTS["sbp"].fields,
    "dbp": ("sitting_blood_pressure_diastolic", "sitting_second_blood_pressure_diastolic"),
}
SLEEP = ("ahi", "sleep_efficiency", "total_sleep_time", "minimum_nocturnal_spo2", "odi")
SLEEP_CLOCK = ("night", "study_start_time", "study_end_time")
VARIANT = "same_visit_v1__repeat_labels"
WINDOW = pd.Timedelta(days=30)


def join_visit(frame, demo, timestamp):
    result = frame.merge(demo, on=PERSON, how="inner", validate="many_to_one")
    return result.loc[(result[timestamp] - result["anchor"]).abs().le(WINDOW)].copy()


def pressure_pairs(path, columns, demo, task, qt):
    clock = qt.pheno_collection_column(path, None)
    rows = qt.read_pheno(path, [clock, *columns])
    panel = rows.loc[rows["stage"].eq(V1), [PERSON, clock, *columns]].copy()
    panel["observed"] = qt.timestamp(panel.pop(clock))
    first, second = (pd.to_numeric(panel.pop(c), errors="coerce") for c in columns)
    low, high = ENDPOINTS[task].low, ENDPOINTS[task].high
    panel["reading_one"], panel["reading_two"] = first, second
    paired = panel.loc[first.between(low, high) & second.between(low, high) & panel["observed"].notna()]
    aligned = join_visit(paired.drop_duplicates(), demo, "observed")
    ambiguous = aligned[PERSON].duplicated(keep=False)
    selected = aligned.loc[~ambiguous].copy()
    selected["target"] = selected[["reading_one", "reading_two"]].mean(axis=1)
    return selected, {
        "source_clock": clock,
        "dated_paired_rows": int(len(paired)),
        "ambiguous_near_visit_people": int(aligned.loc[ambiguous, PERSON].nunique()),
        "selected_repeat_people_before_complete_features": len(selected),
    }


def sleep_recordings(path, demo, tasks, qt):
    measures = tuple(dict.fromkeys(field for task in tasks for field in ENDPOINTS[task].fields))
    rows = qt.read_pheno(path, [*SLEEP_CLOCK, *measures])
    nights = rows.loc[rows["stage"].eq(V1)].drop_duplicates().copy()
    for source, field in (("study_start_time", "start"), ("study_end_time", "end")):
        clock = nights[source]
        if not isinstance(clock.dtype, pd.DatetimeTZDtype):
            raise ValueError("Expected a timezone-aware WatchPAT acquisition timestamp.")
        nights[field] = clock.dt.tz_convert("UTC")
    duration = nights["end"] - nights["start"]
    valid = nights["night"].notna() & duration.gt(pd.Timedelta(0)) & duration.le(pd.Timedelta(days=1))
    nights = join_visit(nights.loc[valid], demo, "start")
    nights = nights.loc[(nights["end"] - nights["anchor"]).abs().le(WINDOW)].copy()
    local_start = nights["start"].dt.tz_convert("Asia/Jerusalem").dt.tz_localize(None)
    nights["local_night"] = (local_start - pd.Timedelta(hours=12)).dt.normalize()
    nights = nights.sort_values([PERSON, "start", "end"])
    duplicate_night = nights.duplicated([PERSON, "local_night"], keep=False)
    overlaps = nights.groupby(PERSON)["end"].shift().gt(nights["start"])
    ambiguous_people = nights.loc[duplicate_night | overlaps, PERSON].unique()
    nights = nights.loc[~nights[PERSON].isin(ambiguous_people)].copy()
    numeric = nights[list(measures)].apply(pd.to_numeric, errors="coerce")
    nights[list(measures)] = numeric.replace([float("inf"), -float("inf")], float("nan"))
    return nights, int(len(ambiguous_people))


def sleep_pairs(nights, endpoint, demo):
    values = measurement_values(nights, endpoint)
    valid = values.between(endpoint.low, endpoint.high)
    reading = nights.loc[valid, [PERSON]].assign(value=values.loc[valid])
    groups = reading.groupby(PERSON, sort=False)
    target = groups["value"].agg(target="mean", reading_one="first", valid_nights="size")
    target["reading_two"] = reading.loc[groups.cumcount().eq(1)].set_index(PERSON)["value"]
    distinct = target.loc[target["valid_nights"].ge(2)].reset_index()
    result = distinct.merge(demo, on=PERSON, how="inner", validate="one_to_one")
    return result, {
        "valid_nights_per_repeat_complete_person": {
            str(key): int(n) for key, n in result["valid_nights"].value_counts().sort_index().items()
        },
        "selected_repeat_people_before_complete_features": len(result),
    }


def run(root, pilot, preflight, draws):
    qt, _, _ = legacy_modules(pilot)
    paths = {name: root / PHENO[name] for name in ("pressure", "sleep", "events", "bmi")}
    fingerprints, snapshots = {}, {}
    for name, path in paths.items():
        fingerprints[name], snapshots[name] = qt.source_fingerprint(path)
    demo, _ = v1_demographics(paths, qt)
    pressure_fields = set(pq.read_schema(paths["pressure"]).names)
    sleep_fields = set(pq.read_schema(paths["sleep"]).names)
    sleep_tasks = [task for task in SLEEP if set((*SLEEP_CLOCK, *ENDPOINTS[task].fields)) <= sleep_fields]
    nights, ambiguous = sleep_recordings(paths["sleep"], demo, sleep_tasks, qt) if sleep_tasks else (None, 0)

    records = []
    for task in (*PRESSURE, *SLEEP):
        endpoint = ENDPOINTS[task]
        if task in PRESSURE and set(PRESSURE[task]) <= pressure_fields:
            source_fields = (*PRESSURE[task],)
            frame, details = pressure_pairs(paths["pressure"], source_fields, demo, task, qt)
            reference = "Mean of two documented seated readings, both individually within the declared range."
        elif task in sleep_tasks:
            source_fields = (*endpoint.fields, *SLEEP_CLOCK)
            frame, details = sleep_pairs(nights, endpoint, demo)
            details["people_with_ambiguous_near_visit_nights"] = ambiguous
            reference = "Mean over all qualified V1 WatchPAT nights within 30 days of the visit, with at least two."
        else:
            records.append({"task_id": task, "variant_id": VARIANT, "status": "source_or_contract_unavailable",
                            "reason": "repeat_fields_unavailable"})
            continue

        spec = spec_for(
            task, VARIANT, reference, f"{paths[endpoint.family]}:" + ",".join(source_fields),
            "V1 contemporaneous recovery on repeat-complete people",
            relation="variant" if task == "dbp" else "original_definition", base=BASE,
            time_policy="V1 age, sex and BMI only. Both source readings and the reference are withheld from predictors.",
        )
        record = evaluate_repeat_labels(frame, spec, preflight=preflight, draws=draws)
        records.append({**record, "source_pair_qc": details})
    for name, path in paths.items():
        state = path.stat()
        if snapshots[name] != (state.st_size, state.st_mtime_ns, state.st_dev, state.st_ino):
            raise ValueError("A fingerprinted source changed during the repeat-label comparison.")
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "scope": "Matched HPP V1 participants with verified repeated BP readings or distinct eligible WatchPAT nights.",
        "aggregate_only": True,
        "split_namespace": NAMESPACE,
        "sources": fingerprints,
        "status_counts": dict(Counter(record["status"] for record in records)),
        "tasks": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized Weizmann SGE compute node.")
    if args.output.exists():
        parser.error("Use a fresh aggregate output path.")
    os.umask(0o077)
    report = run(args.pheno_root, args.pilot_dir, args.preflight, args.draws)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
