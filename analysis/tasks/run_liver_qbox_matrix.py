"""Evaluate documented hepatic Q-box variants on an authorized Weizmann node."""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from run_chemistry_body_matrix import CURRENT, FROZEN, fingerprint, variants_for
from run_non_cbc_matrix import (
    BASE,
    NAMESPACE,
    ROOT,
    SOURCE_ERRORS,
    Endpoint,
    assessed,
    legacy_modules,
    safe_failure,
    spec_for,
    v1_demographics,
    visit_table,
)


@dataclass(frozen=True)
class Release:
    name: str
    table: str
    dictionary: str
    documented_location: str
    type_column: str
    timestamp_type: str
    covariates: dict[str, str]


RELEASES = (
    Release("Weizmann Pheno current 10K Q-box", "liver_ultrasound/10k/liver_us.parquet",
            "liver_ultrasound/10k/4-liver_ultrasound_data_dictionary.csv",
            "liver_us.parquet", "value_type", "Time", CURRENT),
    Release("Weizmann Pheno v1.2 raw Q-box", "v1.2/liver_ultrasound/liver_ultrasound.parquet",
            "v1.2/liver_ultrasound/metadata/liver_ultrasound_data_dictionary.csv",
            "liver_ultrasound/liver_ultrasound.parquet", "field_type", "Datetime", FROZEN),
)
ENDPOINTS = {
    "liver_stiffness": Endpoint("liver", ("elasticity_qbox_mean",), 2, 75, "kPa"),
    "liver_attenuation": Endpoint("liver", ("attenuation_coefficient_qbox",), 0.10, 1.50, "dB/cm/MHz"),
}
VARIANTS = {
    "liver_stiffness": ("qbox_same_visit_v1", "qbox_v1_to_v2"),
    "liver_attenuation": ("qbox_same_visit_v1",),
}


def verify_dictionary(path, release, field, unit, time_field):
    expected = {
        field: ("Continuous", unit, "float"),
        time_field: ((release.timestamp_type, "", "datetime64[ns, Asia/Jerusalem]")
                     if time_field == "collection_timestamp" else ("Date", "", "datetime64[ns]")),
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        matches = {name: [] for name in expected}
        for row in csv.DictReader(stream):
            name = row["tabular_field_name"]
            if name in matches and row["relative_location"] == release.documented_location:
                matches[name].append((row[release.type_column], row["units"], row["pandas_dtype"]))
    if any(matches[name] != [contract] for name, contract in expected.items()):
        raise ValueError("The release dictionary does not bind the declared target and acquisition clock.")


def verify_schema(path, field, qt):
    schema = pq.read_schema(path)
    time_field = qt.pheno_collection_column(path, None)
    required = {"participant_id", "cohort", "research_stage", field, time_field}
    if any(schema.get_field_index(name) < 0 for name in required):
        raise ValueError("Declared hepatic field, acquisition clock or 10K keys unavailable.")
    if not pa.types.is_floating(schema.field(field).type):
        raise ValueError("The Q-box field is not floating point as documented.")
    observed = schema.field(time_field).type
    stamp = pa.types.is_timestamp(observed)
    if time_field == "collection_timestamp":
        # The shared visit reader interprets naive lab timestamps in Jerusalem.
        if not stamp or observed.tz not in (None, "Asia/Jerusalem", "UTC"):
            raise ValueError("Collection timestamp storage has an unsupported timezone.")
    elif time_field != "collection_date" or not (pa.types.is_date(observed) or stamp and observed.tz is None):
        raise ValueError("Collection date is not stored as a plain calendar date.")
    return time_field


def select_source(root, endpoint, qt, tracked):
    audits = []
    field = endpoint.fields[0]
    for release in RELEASES:
        path, dictionary = root / release.table, root / release.dictionary
        inputs = {name: root / relative for name, relative in release.covariates.items()}
        missing = [str(source) for source in (path, dictionary, *inputs.values()) if not tracked(source)]
        audit = {"release": release.name, "table": str(path), "dictionary": str(dictionary)}
        audits.append(audit)
        if missing:
            audit.update(status="required_sources_unavailable", required_sources_unavailable=missing)
            continue
        try:
            time_field = verify_schema(path, field, qt)
            verify_dictionary(dictionary, release, field, endpoint.unit, time_field)
        except SOURCE_ERRORS as error:
            audit.update(status="contract_unavailable", error_type=type(error).__name__)
            continue
        audit.update(status="contract_verified", field=field, unit=endpoint.unit, collection_clock=time_field)
        return (release, path, inputs, time_field), audits
    return None, audits


def run(root, pilot, selected, preflight, draws):
    qt, _, _ = legacy_modules(pilot)
    fingerprints, snapshots, demos, rows = {}, {}, {}, []

    def tracked(path):
        return fingerprint(path, qt, fingerprints, snapshots)

    for task, endpoint in ENDPOINTS.items():
        if selected and task not in selected:
            continue
        chosen, audits = select_source(root, endpoint, qt, tracked)
        if chosen is None:
            rows.extend({"task_id": task, "variant_id": variant, "status": "source_or_contract_unavailable",
                         "source_audit": audits} for variant in VARIANTS[task])
            continue
        release, path, inputs, verified_time = chosen
        try:
            demo_key = tuple(inputs.values())
            if demo_key not in demos:
                demos[demo_key] = v1_demographics(inputs, qt)
            demo, bmi_time = demos[demo_key]
            visits, actual_time, qc = visit_table(path, endpoint, qt)
            if actual_time != verified_time:
                raise ValueError("Visit adapter selected a different collection clock.")
            frames = variants_for(visits, demo, list(BASE), actual_time, bmi_time, qt)
        except SOURCE_ERRORS as error:
            rows.extend({**safe_failure(task, variant, error), "source_audit": audits}
                        for variant in VARIANTS[task])
            continue
        definition = (f"Participant-stage mean of documented Q-box {endpoint.fields[0]}, "
                      f"restricted to {endpoint.low:g}–{endpoint.high:g} {endpoint.unit}.")
        for variant, frame in zip(VARIANTS[task], frames):
            future = variant == "qbox_v1_to_v2"
            spec = spec_for(
                task, variant, definition, str(path) + ":" + endpoint.fields[0],
                "V1 to V2" if future else "V1 contemporaneous recovery", relation="variant", history=future,
                time_policy=("V1 prior Q-box measured within ±30 days of the visit anchor; all V1 inputs "
                             "strictly before the first V2 target reading." if future else
                             "V1 Q-box measurements within ±30 days of the unique V1 event. "
                             "Demographics only as predictors."),
            )
            spec["source_release"] = release.name
            try:
                row = assessed(frame, spec, preflight, draws, cohort_qc=qc, source_time_column=actual_time)
            except SOURCE_ERRORS as error:
                row = safe_failure(task, variant, error)
            rows.append({**row, "source_audit": audits})

    for path, frozen in snapshots.items():
        state = path.stat()
        if frozen != (state.st_size, state.st_mtime_ns, state.st_dev, state.st_ino):
            raise ValueError("A verified input source changed during execution.")
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "scope": "Weizmann HPP documented Q-box liver variants",
        "aggregate_only": True,
        "split_namespace": NAMESPACE,
        "sources": {str(path): value for path, value in fingerprints.items()},
        "status_counts": dict(Counter(row["status"] for row in rows)),
        "tasks": rows,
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
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized laboratory SGE compute node.")
    os.umask(0o077)
    try:
        report = run(args.pheno_root, args.pilot_dir, args.task, args.preflight, args.draws)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except SOURCE_ERRORS as error:
        parser.error(f"Liver run stopped ({type(error).__name__}); no person-level output.")
