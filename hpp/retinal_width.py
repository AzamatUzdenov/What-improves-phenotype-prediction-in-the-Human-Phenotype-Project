"""Evaluate the numeric AutoMorph width that was stored in the HPP release."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from hpp.retinal import (
    DICTIONARY,
    EYES,
    ROOT,
    InputError,
    candidate_frames,
    digest,
    evaluate_task,
    legacy_modules,
    receipt_payload,
    source_snapshot,
    v1_demographics,
    validated_captures,
)
from hpp.retinal_quality import metric_bound_captures, source_links

FIELDS = {
    "fundus_artery_average_width": ("artery_average_width", 0, 100000, "archived AutoMorph units"),
    "fundus_vein_average_width": ("vein_average_width", 0, 100000, "archived AutoMorph units"),
}


def upstream(mode, source_hashes):
    result, receipt = Path(f"{mode}.aggregate.json"), Path(f"{mode}.receipt.json")
    contents = receipt_payload(result, receipt, mode)
    if contents["source_sha256"] != source_hashes or contents["aggregate_only"] is not True:
        raise InputError("The earlier source audit cannot be verified.")
    return contents, digest(result), digest(receipt)


def run(pilot, eligibility, receipt):
    paths, hashes = source_snapshot()
    optical = {key: val for key, val in hashes.items() if not key.startswith("routed_")}
    qc, qc_hash, qc_receipt = upstream("retinal_source_audit", optical)
    replay, replay_hash, replay_receipt = upstream("retinal_width_replay", optical)
    wide, hits, audit = source_links()
    if (audit["unique_capture_links"] != audit["same_discrete_quality"] or
            any(audit[key] != qc["audit"][key] for key in ("by_stage_eye", "central_good", "unique_capture_links"))):
        raise InputError("The reassembled capture-quality evidence changed.")
    with (ROOT / DICTIONARY).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    transform = {}
    for vessel in ("artery", "vein"):
        field = f"{vessel}_average_width"
        for side in EYES:
            matches = [r for r in rows if r["tabular_field_name"] == f"{field}_{side}"]
            if (len(matches) != 1 or matches[0]["units"].strip().lower() != "pixels" or
                    matches[0]["relative_location"] != "fundus.parquet"):
                raise InputError("Historical numeric field/unit needs a verified dictionary.")
        observed = replay["features"][vessel]["comparisons"]["times_scale_resolution"]
        if (observed["pairs"] != audit["central_good"] or
                observed["equal_within_rtol_1e_10"] != observed["pairs"] or observed["pairs"] == 0):
            raise InputError("The historical width cannot be reproduced on all strict capture pairs.")
        numeric = f"rescaled_source_{vessel}"
        scale = hits["Scale_resolution"].where(np.isfinite(hits["Scale_resolution"]) & hits["Scale_resolution"].gt(0))
        hits[numeric] = hits[f"Average_width_{vessel}"] * scale
        transform[numeric] = field
    captures, binding = validated_captures(metric_bound_captures(wide, hits, transform), FIELDS)
    qt, _, _ = legacy_modules(pilot)
    demo, bmi_time = v1_demographics({"events":paths["routed_events"], "bmi":paths["routed_bmi"]}, qt)
    candidates, coverage = candidate_frames(list(FIELDS), captures, binding, demo, bmi_time, qt, FIELDS)
    for _, spec in candidates:
        spec["target_definition"] += " Stored width equals M3 segment width multiplied by M0 Scale_resolution."
    checks = [evaluate_task(f,s,preflight=True,draws=4000) for f,s in candidates]
    result = {
        "scope":"Bilateral archived AutoMorph artery and vein width on eligible visits",
        "contract":"10k-automorph-m0-m1-scaled-width-v1",
        "mode":"preflight", "preflight":True, "aggregate_only":True, "source_sha256":hashes,
        "source_audit_aggregate_sha256":qc_hash, "source_audit_receipt_sha256":qc_receipt,
        "width_replay_aggregate_sha256":replay_hash, "width_replay_receipt_sha256":replay_receipt,
        "width_scale_interpretation":"Historical release units labeled pixels. Physical calibration unverified.",
        "coverage":coverage, "tasks":checks,
    }
    if eligibility is not None:
        if receipt_payload(eligibility,receipt,"retinal_width_bound_eligibility") != result:
            raise InputError("The width cohorts, sources or protocols changed after eligibility.")
        result.update(mode="evaluation",preflight=False,eligibility_aggregate_sha256=digest(eligibility),
                      eligibility_receipt_sha256=digest(receipt))
        result["tasks"] = [evaluate_task(f,s,preflight=False,draws=4000)
                           if c["status"] == "preflight_ready" else c
                           for (f,s),c in zip(candidates,checks)]
    if {k:digest(p) for k,p in paths.items()} != hashes:
        raise InputError("A source changed during the run.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--eligibility", type=Path)
    parser.add_argument("--eligibility-receipt",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID") or (args.eligibility is None) != (args.eligibility_receipt is None):
        parser.error("Use a Weizmann compute node and paired eligibility evidence.")
    with args.output.open("x") as stream:
        json.dump(run(args.pilot_dir.resolve(),args.eligibility,args.eligibility_receipt),
                  stream,indent=2,allow_nan=False)
