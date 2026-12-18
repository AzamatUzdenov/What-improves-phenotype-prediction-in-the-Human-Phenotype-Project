"""Evaluate M0/M1-bound bilateral AutoMorph targets on protected Weizmann nodes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from hpp.chemistry_body import variants_for
from hpp.provenance import receipt_payload
from hpp.retinal_quality import bound_captures, source_files
from hpp.scalar import (
    BASE,
    PERSON,
    PHENO,
    ROOT,
    V1,
    V2,
    legacy_modules,
    spec_for,
    v1_demographics,
)
from methods.cohorts import InputError
from methods.scoring import evaluate_task

CONTRACT = "10k-automorph-m0-m1-bilateral-v1"
SOURCE = "fundus/10k/fundus.parquet"
DICTIONARY = "fundus/10k/3-fundus_data_dictionary.csv"
FIELDS = {
    "fundus_artery_fractal_dimension": ("artery_fractal_dimension", 1, 2, "unitless"),
    "fundus_artery_vessel_density": ("artery_vessel_density", 0, 1, "artery-mask area fraction"),
}
EYES = ("left", "right")
STAGES = (V1, V2)
KEYS = [PERSON, "stage"]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def source_snapshot():
    paths = source_files()
    if (not isinstance(paths, dict) or not paths
            or any(not isinstance(k, str) or not k for k in paths)
            or {"routed_events", "routed_bmi"} & paths.keys()):
        raise InputError("The capture adapter must declare its source files.")
    paths = {key: Path(path).resolve(strict=True) for key, path in paths.items()}
    declared = set(paths.values())
    for rel in (SOURCE, DICTIONARY):
        if (ROOT / rel).resolve(strict=True) not in declared:
            raise InputError("Retinal values and units must bind to the documented 10K export.")
    if len(declared) < 4:
        raise InputError("Distinct per-capture M0 and M1 source files are required.")
    paths.update(routed_events=ROOT / PHENO["events"], routed_bmi=ROOT / PHENO["bmi"])
    hashes = {key: digest(path) for key, path in paths.items()}
    return paths, hashes


def verify_dictionary():
    with (ROOT / DICTIONARY).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for field, _, _, _ in FIELDS.values():
        for eye in EYES:
            match = [row for row in rows if row["tabular_field_name"] == f"{field}_{eye}"]
            if len(match) != 1 or match[0]["relative_location"] != "fundus.parquet":
                raise InputError("The historical dictionary does not bind both eyes to the numeric export.")


def validated_captures(frame=None, fields=FIELDS):
    if frame is None:
        frame = bound_captures()
    value_fields = [entry[0] for entry in fields.values()]
    cols = [PERSON, "research_stage", "eye", "observed", "capture_id", *value_fields]
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or not set(cols) <= set(frame):
        raise InputError("The capture audit did not provide the required numeric and provenance fields.")
    binding = frame.attrs.get("metric_binding")
    if (not isinstance(binding, dict) or set(binding) != set(value_fields)
            or any(set(by_stage) != set(STAGES) for by_stage in binding.values())):
        raise InputError("The capture audit did not provide both visit-level M3 agreement traces.")
    data = frame[cols].rename(columns={"research_stage": "stage"}).copy()
    if (not pd.api.types.is_integer_dtype(data[PERSON])
            or data[PERSON].isna().any() or data[PERSON].lt(1).any()):
        raise InputError("Invalid canonical participant identifiers in the source-bound captures.")
    identity = data["capture_id"].astype("string").str.strip()
    if identity.isna().any() or identity.eq("").any() or identity.duplicated().any():
        raise InputError("Each certified numeric row must bind to one unique capture.")
    if not data["eye"].isin(EYES).all() or not data["stage"].isin(STAGES).all():
        raise InputError("The source-bound capture laterality or visit is invalid.")
    if not isinstance(data["observed"].dtype, pd.DatetimeTZDtype) or data["observed"].isna().any():
        raise InputError("Certified captures require explicit timezone-aware acquisition times.")
    if any(not pd.api.types.is_numeric_dtype(data[field])
           or pd.api.types.is_bool_dtype(data[field]) for field in value_fields):
        raise InputError("A source-bound morphology field is not numeric.")
    data[PERSON] = data[PERSON].astype("string")
    data["observed"] = data["observed"].dt.tz_convert("UTC")
    data["capture_id"] = identity
    return data.sort_values("capture_id").drop(columns="capture_id"), binding


def eye_means(captures, field):
    per_eye = captures.groupby([*KEYS, "eye"], as_index=False).agg(
        value=(field, "mean"), first=("observed", "min"), last=("observed", "max"),
    )
    left, right = (per_eye.loc[per_eye["eye"].eq(side), [*KEYS, "value", "first", "last"]] for side in EYES)
    paired = left.merge(right, on=KEYS, validate="one_to_one", suffixes=("_left", "_right"))
    visits = paired[KEYS].assign(
        value=paired[["value_left", "value_right"]].mean(axis=1),
        first=paired["first_left"].where(paired["first_left"].le(paired["first_right"]), paired["first_right"]),
        last=paired["last_left"].where(paired["last_left"].ge(paired["last_right"]), paired["last_right"]),
    )
    return visits, left, right


def bilateral(data, field, lower, upper):
    good = data.loc[data[field].between(lower, upper)]
    before, left, right = eye_means(good, field)
    finite = np.isfinite(data[field].to_numpy(dtype=float, na_value=np.nan))
    after, _, _ = eye_means(data.loc[finite], field)
    after = after.loc[after["value"].between(lower, upper)]
    checks = before.merge(after, on=KEYS, how="outer", validate="one_to_one",
                          suffixes=("_before", "_after"), indicator=True)
    agreed = checks["_merge"].eq("both")
    for column in ("value", "first", "last"):
        agreed &= checks[f"{column}_before"].eq(checks[f"{column}_after"])
    visits = before.merge(checks.loc[agreed, KEYS], on=KEYS, validate="one_to_one")
    coverage = {
        stage: {
            "certified_capture_rows": int(data["stage"].eq(stage).sum()),
            "in_range_capture_rows": int(good["stage"].eq(stage).sum()),
            "left_eye_participant_visits": int(left["stage"].eq(stage).sum()),
            "right_eye_participant_visits": int(right["stage"].eq(stage).sum()),
            "range_order_disagreements_or_unpaired": int((checks["stage"].eq(stage) & ~agreed).sum()),
            "bilateral_targets_before_temporal_checks": int(visits["stage"].eq(stage).sum()),
        }
        for stage in STAGES
    }
    return visits, coverage


def candidate_frames(tasks, captures, binding, demographics, bmi_time_field, qt, fields=FIELDS):
    candidates = []
    coverage = {}
    for task in tasks:
        field, lower, upper, unit = fields[task]
        visits, coverage[task] = bilateral(captures, field, lower, upper)
        for stage in STAGES:
            evidence = binding[field][stage]
            if (evidence["retained_metric_m3_pairs"] != evidence["retained_metric_m3_matches"]
                    or coverage[task][stage]["in_range_capture_rows"] > evidence["retained_metric_m3_matches"]):
                raise InputError("A retinal target depends on a capture without M3 agreement.")
            coverage[task][stage].update(evidence)
        current, forecast = variants_for(visits, demographics, BASE, "collection_timestamp", bmi_time_field, qt)
        for frame, history in ((current, False), (forecast, True)):
            variant = "v1_to_v2_m0_m1_bound_bilateral" if history else "same_visit_v1_m0_m1_bound_bilateral"
            temporal = (
                "All contributing V1 captures are within 30 days of the V1 visit, and the latest "
                "history capture, V1 demographics and BMI precede the first V2 target capture."
                if history else
                "The V1 event and all contributing captures are within 30 days. "
                "The predictors contain V1 age, sex and BMI."
            )
            spec = spec_for(
                task, variant,
                f"Retain source-confirmed good central AutoMorph captures of {field} within "
                f"{lower:g}–{upper:g} {unit}, average recaptures within eye, then take the equal-weight bilateral mean.",
                f"Pheno/{SOURCE}:{field}; primary M0 image and M1 quality manifests",
                "V1 to V2 forecast" if history else "V1 contemporaneous recovery",
                relation="original_definition", history=history, time_policy=temporal,
            )
            spec.update(
                source_release="Weizmann Pheno 10K AutoMorph with primary M0/M1 capture QC",
                source_snapshot="Bound measurement and target construction on an exact-source subset. "
                                "Evaluate with the project participant split and model tracks.",
            )
            candidates.append((frame, spec))
    return candidates, coverage


def run(pilot, tasks, draws, source_audit, source_receipt, eligibility=None, receipt=None):
    if os.environ.get("PHENOBENCH_EVALUATION"):
        raise InputError("The bound retinal route uses the common paired scalar evaluation only.")
    paths, hashes = source_snapshot()
    verify_dictionary()
    audited = receipt_payload(source_audit, source_receipt, "retinal_source_audit")
    expected_source_hashes = {key: value for key, value in hashes.items() if not key.startswith("routed_")}
    if (audited.get("aggregate_only") is not True or audited.get("status") != "source_audited"
            or audited.get("source_sha256") != expected_source_hashes):
        raise InputError("The audited source files differ from the retinal target inputs.")
    qt, _, _ = legacy_modules(pilot)
    demographics, bmi_time_field = v1_demographics(
        {"events": paths["routed_events"], "bmi": paths["routed_bmi"]}, qt,
    )
    captures, binding = validated_captures()
    if audited["audit"]["metric_binding"] != binding:
        raise InputError("M3 capture agreement differs from the audited snapshot.")
    candidates, coverage = candidate_frames(tasks, captures, binding, demographics, bmi_time_field, qt)
    checks = [evaluate_task(frame, spec, preflight=True, draws=draws) for frame, spec in candidates]
    output = {
        "scope": "Source-bound fundus artery fractal dimension and mask density, on both visit horizons where supported",
        "contract": CONTRACT,
        "mode": "preflight",
        "preflight": True,
        "aggregate_only": True,
        "source_sha256": hashes,
        "source_audit_aggregate_sha256": digest(source_audit),
        "source_audit_receipt_sha256": digest(source_receipt),
        "coverage": coverage,
        "tasks": checks,
    }
    if eligibility is not None:
        if receipt_payload(eligibility, receipt, "retinal_bound_eligibility") != output:
            raise InputError("Eligibility changed across immutable sources, cohorts or splits.")
        output["mode"] = "evaluation"
        output["preflight"] = False
        output["eligibility_aggregate_sha256"] = digest(eligibility)
        output["eligibility_receipt_sha256"] = digest(receipt)
        output["tasks"] = [
            evaluate_task(frame, spec, preflight=False, draws=draws)
            if check["status"] == "preflight_ready" else check
            for (frame, spec), check in zip(candidates, checks)
        ]
    if {key: digest(path) for key, path in paths.items()} != hashes:
        raise InputError("A verified retinal source changed during this run.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-audit", required=True, type=Path)
    parser.add_argument("--source-audit-receipt", required=True, type=Path)
    parser.add_argument("--eligibility", type=Path)
    parser.add_argument("--eligibility-receipt", type=Path)
    parser.add_argument("--task", action="append", choices=tuple(FIELDS))
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID"):
        parser.error("Use an approved Weizmann SGE compute node.")
    if (args.eligibility is None) != (args.eligibility_receipt is None):
        parser.error("Scoring requires both the immutable eligibility aggregate and its receipt.")
    tasks = args.task or list(FIELDS)
    if len(tasks) != len(set(tasks)):
        parser.error("List each chosen task once.")
    result = run(args.pilot_dir.resolve(), tasks, args.draws, args.source_audit, args.source_audit_receipt,
                 args.eligibility, args.eligibility_receipt)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
