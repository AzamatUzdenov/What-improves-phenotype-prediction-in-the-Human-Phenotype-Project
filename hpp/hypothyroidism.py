"""Compare V1 reported hypothyroidism with explicitly reported no diagnoses on Weizmann."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hpp.curated_status import safe_count
from hpp.scalar import (
    PERSON,
    PHENO,
    ROOT,
    V1,
    legacy_modules,
    spec_for,
    v1_demographics,
)
from methods.cohorts import InputError
from methods.scoring import evaluate_task

TASK = "hypothyroidism_status"
VARIANT = "v1_reported_hypothyroidism_vs_no_reported_diagnoses"
WIDE = "medical_conditions/10k/medical_conditions.parquet"
RAW = "10K/warehouse/medical_condition.csv"
CODES = ("hypothyroidism", "acquired_hypothyroidism")
NO_CONDITION = "אין אבחנות רפואיות"
LOADER = Path(os.environ["LAB_LOADERS"]) / "MedicalConditionLoader.py"
LOADER_SHA256 = "0d67c18f213b824027e22ace1b3ab916b267a091f272cfd435e3923c6add3c6a"
DICTIONARY = "medical_conditions/10k/21-medical_conditions_data_dictionary.csv"
DICTIONARY_SHA256 = "0f2ad32242b8cc69cfe5786a0901a28c4015636f931123138e523fb57aee7d10"


def labels(qt, membership, codes=CODES):
    path = ROOT / WIDE
    schema = pq.ParquetFile(path).schema_arrow
    for field in codes:
        if schema.names.count(field) != 1:
            raise InputError("A documented medical-condition status field is absent or duplicated.")
        dtype = schema.field(field).type
        if pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        if not pa.types.is_boolean(dtype):
            raise InputError("A documented medical-condition field is not Boolean.")
    wide = qt.read_pheno(path, list(codes))
    wide = wide.loc[wide["stage"].eq(V1) & wide[PERSON].isin(membership)]
    explicit_cases = set(wide.loc[wide[list(codes)].eq(True).any(axis=1), PERSON])

    raw = pd.read_csv(ROOT.parent / RAW, usecols=[PERSON, "research_stage", "name"], dtype="string")
    raw = raw.loc[raw["research_stage"].eq(V1) & raw["name"].notna(), [PERSON, "name"]].copy()
    identifiers = raw[PERSON].str.strip()
    canonical = identifiers.str.lstrip("0")
    if not (identifiers.str.fullmatch(r"[0-9]+", na=False) & canonical.fillna("").ne("")).all():
        raise InputError("The warehouse baseline medical-condition source has invalid participant IDs.")
    mapping = pd.DataFrame({"reported": identifiers, PERSON: canonical}).drop_duplicates()
    if mapping[PERSON].duplicated().any():
        raise InputError("The warehouse baseline medical-condition source has colliding participant IDs.")
    raw[PERSON] = canonical
    raw = raw.loc[raw[PERSON].isin(membership)]
    marker = raw["name"].str.strip().eq(NO_CONDITION)
    no_diagnosis = set(raw.loc[marker, PERSON])
    other_entries = set(raw.loc[~marker, PERSON])
    conflict = explicit_cases & no_diagnosis
    cases = explicit_cases - conflict
    controls = no_diagnosis - other_entries - conflict
    rows = [(person, 1) for person in sorted(cases)] + [(person, 0) for person in sorted(controls)]
    return pd.DataFrame(rows, columns=[PERSON, "target"]), {
        "explicit_case_count": safe_count(len(cases)),
        "explicit_control_count": safe_count(len(controls)),
        "conflicting_dual_source_count": safe_count(len(conflict)),
        "no_diagnosis_marker_with_other_raw_entries_count": safe_count(len(no_diagnosis & other_entries)),
    }


def verify_sources():
    if hashlib.sha256(LOADER.read_bytes()).hexdigest() != LOADER_SHA256:
        raise InputError("The reviewed medical-condition loader changed; recheck the no-diagnosis marker.")
    if hashlib.sha256((ROOT / DICTIONARY).read_bytes()).hexdigest() != DICTIONARY_SHA256:
        raise InputError("The reviewed 10K diagnostic codebook changed; recheck the condition fields.")


def run(pilot, preflight, draws):
    verify_sources()
    qt, _, _ = legacy_modules(pilot)
    paths = {key: ROOT / PHENO[key] for key in ("events", "bmi")}
    registry = qt.read_pheno(paths["events"], [])
    membership = set(registry.loc[registry["stage"].eq(V1), PERSON])
    endpoint, counts = labels(qt, membership)
    demographic, time_field = v1_demographics(paths, qt)
    spec = spec_for(
        TASK, VARIANT, "Explicit reported hypothyroidism versus explicit report of no medical diagnoses",
        f"Pheno/{WIDE} + {RAW}", "V1 same-stage reported conditions", relation="variant",
        base=("age", "sex"), added=("bmi",),
        time_policy=f"Explicit V1 labels; V1 demographics and {time_field} BMI dated within 30 days of V1",
    )
    spec.update({"kind": "binary", "source_release": "Weizmann 10K Pheno and 10K Warehouse",
                 "minimum_class_n": 10})
    matched = endpoint.merge(demographic[[PERSON, "age", "sex", "bmi"]], on=PERSON, validate="one_to_one")
    result = evaluate_task(matched, spec, preflight=preflight, draws=draws)
    return {"mode": "eligibility_only" if preflight else "common_paired_scoring",
            "scope": "Weizmann V1 explicitly reported condition case/control variant",
            "codebook_sha256": DICTIONARY_SHA256, "medical_condition_loader_sha256": LOADER_SHA256,
            "rows": [{**result, "label_counts": counts}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--draws", type=int, default=1000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.getenv("JOB_ID"):
        parser.error("Submit the adapter on an approved Weizmann SGE compute node.")
    result = run(args.pilot_dir.resolve(), args.preflight, args.draws)
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
