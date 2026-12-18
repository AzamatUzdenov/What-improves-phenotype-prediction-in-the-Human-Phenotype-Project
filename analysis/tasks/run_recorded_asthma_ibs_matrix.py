"""Evaluate documented V1 reported-condition variants for asthma and IBS."""

import argparse
import json
import os
from pathlib import Path

from run_hypothyroidism_matrix import (
    DICTIONARY_SHA256,
    LOADER_SHA256,
    RAW,
    WIDE,
    labels,
    verify_sources,
)
from run_non_cbc_matrix import (
    PERSON,
    PHENO,
    ROOT,
    SOURCE_ERRORS,
    V1,
    legacy_modules,
    safe_failure,
    spec_for,
    v1_demographics,
)
from score_matrix import evaluate_task

VARIANT = "v1_reported_condition_vs_no_reported_diagnoses"
ENDPOINTS = {
    "asthma_status": ("Asthma or allergic asthma reported at V1", ("asthma", "allergic_asthma")),
    "irritable_bowel_syndrome_status": ("Irritable bowel syndrome reported at V1", ("irritable_bowel_syndrome",)),
}


def run(pilot, selected, preflight, draws):
    verify_sources()
    qt, _, _ = legacy_modules(pilot)
    paths = {key: ROOT / PHENO[key] for key in ("events", "bmi")}
    registry = qt.read_pheno(paths["events"], [])
    membership = set(registry.loc[registry["stage"].eq(V1), PERSON])
    demographic, time_field = v1_demographics(paths, qt)
    rows = []
    for task in selected:
        description, fields = ENDPOINTS[task]
        details = {"condition_fields": list(fields)}
        try:
            endpoint, counts = labels(qt, membership, fields)
            details["label_counts"] = counts
            matched = endpoint.merge(
                demographic[[PERSON, "age", "sex", "bmi"]], on=PERSON, validate="one_to_one",
            )
            spec = spec_for(
                task, VARIANT, f"{description} versus explicit report of no medical diagnoses",
                f"Pheno/{WIDE} + {RAW}", "V1 same-stage reported conditions", relation="variant",
                base=("age", "sex"), added=("bmi",),
                time_policy=f"Explicit V1 labels; V1 demographics and {time_field} BMI within 30 days of V1",
            )
            spec.update({"kind": "binary", "source_release": "Weizmann 10K Pheno and 10K Warehouse",
                         "minimum_class_n": 10})
            result = evaluate_task(matched, spec, preflight=preflight, draws=draws)
        except (*SOURCE_ERRORS, qt.ContractError) as error:
            result = safe_failure(task, VARIANT, error)
        rows.append({**result, **details})
    return {
        "mode": "eligibility_only" if preflight else "common_paired_scoring",
        "scope": "Weizmann V1 explicit report of asthma or IBS and explicit no-diagnosis controls",
        "codebook_sha256": DICTIONARY_SHA256,
        "medical_condition_loader_sha256": LOADER_SHA256,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=tuple(ENDPOINTS))
    parser.add_argument("--draws", type=int, default=1000)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.getenv("JOB_ID"):
        parser.error("Submit the adapter on an approved Weizmann SGE compute node.")
    selected = tuple(dict.fromkeys(args.task)) if args.task else tuple(ENDPOINTS)
    result = run(args.pilot_dir.resolve(), selected, args.preflight, args.draws)
    with args.output.open("x") as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
