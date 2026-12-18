"""Test the value of bilateral retinal training labels at fixed people or eye budget."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from repeat_labels import evaluate_repeat_labels
from run_bound_targets import (
    FIELDS,
    candidate_frames,
    digest,
    eye_means,
    receipt_payload,
    source_snapshot,
    validated_captures,
    verify_dictionary,
)
from run_non_cbc_matrix import (
    BASE,
    PERSON,
    V1,
    legacy_modules,
    spec_for,
    v1_demographics,
)
from score_matrix import InputError, split_assignment

CONTRACT = "verified-v1-bilateral-retinal-eye-budget-v1"
PROTOCOL = Path(__file__)
ALLOCATION_NAMESPACE = "phenobench-retinal-eye-budget-v1"
MODE = "retinal_eye_budget_eligibility"
VARIANT = "same_visit_v1_m0_m1_bound_bilateral__eye_budget"


def reference(directory):
    contents, checksums = {}, {}
    for mode in ("retinal_source_audit", "retinal_bound_eligibility"):
        output = directory / f"{mode}.aggregate.json"
        receipt = directory / f"{mode}.receipt.json"
        contents[mode] = receipt_payload(output, receipt, mode)
        checksums[mode] = {"aggregate_sha256": digest(output), "receipt_sha256": digest(receipt)}
    return contents, checksums


def one_eye(frame, namespace):
    allocated = frame.assign(
        allocation_hash=frame[PERSON].map(
            lambda person: hashlib.sha256(f"{ALLOCATION_NAMESPACE}|{person}".encode()).hexdigest()
        ),
        role=frame[PERSON].map(lambda person: split_assignment(person, namespace)),
    ).sort_values(["role", "allocation_hash", PERSON])
    choose_left = allocated.groupby("role").cumcount().mod(2).eq(0)
    allocated["reading_one"] = allocated["left"].where(choose_left, allocated["right"])
    allocated["reading_two"] = allocated["right"].where(choose_left, allocated["left"])
    summary = {
        role: {"left": int((allocated["role"].eq(role) & choose_left).sum()),
               "right": int((allocated["role"].eq(role) & ~choose_left).sum())}
        for role in ("train", "validation", "test")
    }
    return allocated[[PERSON, "target", *BASE, "reading_one", "reading_two"]], summary


def frame_for(captures, scalar_frame, field, low, high, namespace):
    bounded = captures.loc[captures["stage"].eq(V1) & captures[field].between(low, high)]
    _, left, right = eye_means(bounded, field)
    paired = left[[PERSON, "value"]].rename(columns={"value": "left"}).merge(
        right[[PERSON, "value"]].rename(columns={"value": "right"}), on=PERSON, validate="one_to_one",
    )
    required = [PERSON, "target", *BASE]
    common = scalar_frame[required].dropna()
    frame = common.merge(paired, on=PERSON, validate="one_to_one")
    if len(frame) != len(common) or not np.array_equal(
        frame["target"].to_numpy(), frame[["left", "right"]].mean(axis=1).to_numpy(),
    ):
        raise InputError("The eye-labelled cohort differs from the exact bilateral source target.")
    return one_eye(frame, namespace)


def run(pilot, reference_dir, eligibility=None, eligibility_receipt=None):
    reference_data, checksums = reference(reference_dir)
    paths, hashes = source_snapshot()
    previous = reference_data["retinal_bound_eligibility"]
    audit = reference_data["retinal_source_audit"]
    if (
        hashes != previous["source_sha256"]
        or any(hashes[k] != value for k, value in audit["source_sha256"].items())
        or previous["source_audit_aggregate_sha256"] != checksums["retinal_source_audit"]["aggregate_sha256"]
        or previous["source_audit_receipt_sha256"] != checksums["retinal_source_audit"]["receipt_sha256"]
    ):
        raise InputError("The inputs differ from the accepted retinal source and participant cohort.")
    verify_dictionary()
    qt, _, _ = legacy_modules(pilot)
    captures, binding = validated_captures()
    if binding != audit["audit"]["metric_binding"]:
        raise InputError("The new eye series changes per-visit M3 linkage.")
    demo, bmi_field = v1_demographics({"events": paths["routed_events"], "bmi": paths["routed_bmi"]}, qt)
    candidates, coverage = candidate_frames(FIELDS, captures, binding, demo, bmi_field, qt)
    previous_rows = {
        row["task_id"]: row for row in previous["tasks"]
        if row["variant_id"] == "same_visit_v1_m0_m1_bound_bilateral" and row["status"] == "preflight_ready"
    }
    if set(previous_rows) != set(FIELDS) or coverage != previous["coverage"]:
        raise InputError("The source coverage differs from the accepted V1 cohort.")
    ready = []
    data = []
    for scalar_frame, old_spec in candidates:
        if "history" in old_spec:
            continue
        task = old_spec["task_id"]
        field, low, high, unit = FIELDS[task]
        old_result = previous_rows[task]
        spec = spec_for(
            task, VARIANT,
            f"Fixed bilateral mean of both confirmed V1 retinal {field} eye summaries ({unit}).",
            old_spec["source_route"], "V1 contemporaneous recovery",
            time_policy=old_spec["feature_time_policy"],
        )
        spec.update(source_release=old_spec["source_release"], equivalence_margin=0.02)
        frame, allocated = frame_for(captures, scalar_frame, field, low, high, spec["split_namespace"])
        row = evaluate_repeat_labels(frame, spec, preflight=True, draws=4000)
        # Labelled denominators can differ because the audited eye cohort already
        # removes unaligned V1 demographics. All matched role counts must agree.
        if any(row["cohort_counts"][role]["common"] != old_result["cohort_counts"][role]["common"]
               for role in ("train", "validation", "test")):
            raise InputError("The repeat-label comparison changes the V1 participants available by role.")
        if any(abs(pair["left"] - pair["right"]) > 1 for pair in allocated.values()):
            raise InputError("The prespecified eye allocation is not balanced within role.")
        details = {"one_eye_by_role_before_even_trim": allocated, "budget_unit": "eligible per-eye mean"}
        ready.append({**row, **details})
        data.append((frame, spec, details))
    output = {
        "mode": "preflight", "preflight": True, "aggregate_only": True, "contract": CONTRACT,
        "protocol_sha256": digest(PROTOCOL), "source_sha256": hashes, "reference": checksums,
        "coverage": coverage, "tasks": ready,
    }
    if eligibility is not None:
        verified = receipt_payload(eligibility, eligibility_receipt, MODE)
        if verified != output or any(row["status"] != "preflight_ready" for row in ready):
            raise InputError("The fixed eligibility, source or cohorts changed before scoring.")
        output.update(mode="evaluation", preflight=False, eligibility_aggregate_sha256=digest(eligibility),
                      eligibility_receipt_sha256=digest(eligibility_receipt))
        output["tasks"] = [
            {**evaluate_repeat_labels(frame, spec, preflight=False, draws=4000), **details}
            for frame, spec, details in data
        ]
    if {key: digest(path) for key, path in paths.items()} != hashes:
        raise InputError("A protected retinal source changed during execution.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--reference-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eligibility", type=Path)
    parser.add_argument("--eligibility-receipt", type=Path)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID"):
        parser.error("This comparison uses protected SGE execution.")
    if (args.eligibility is None) != (args.eligibility_receipt is None):
        parser.error("Scoring requires both the aggregate eligibility and its receipt.")
    result = run(args.pilot_dir, args.reference_dir, args.eligibility, args.eligibility_receipt)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
