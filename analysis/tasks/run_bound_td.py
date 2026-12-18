"""Replay full-field macular tortuosity density and evaluate only bound cohorts."""

import argparse
import csv
import json
import os
import traceback
from pathlib import Path
from unittest.mock import patch

import audit_quality as quality
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from run_bound_targets import (
    DICTIONARY,
    EYES,
    ROOT,
    InputError,
    bilateral,
    candidate_frames,
    digest,
    evaluate_task,
    legacy_modules,
    receipt_payload,
    source_snapshot,
    v1_demographics,
    validated_captures,
)

CONTRACT = "10k-automorph-m0-m1-macular-td-replay-v1"
MACULAR = quality.ROOT / "M3/Macular_centred/Macular_Measurement.parquet"
REPLAY = {f"{vessel.capitalize()}_Tortuosity_density": f"{vessel}_tortuosity_density"
          for vessel in ("artery", "vein")}
FIELDS = {f"fundus_{vessel}_tortuosity_density": (f"{vessel}_tortuosity_density", 0, 2,
                                                  "stored AutoMorph pixel-grid score")
          for vessel in ("artery", "vein")}
STAGES = quality.STAGES
EYES_SET = ("left", "right")
WIDE_KEY = ["participant_id", "research_stage", "array_index", "collection_timestamp", "cohort"]
PLAIN_WIDE_EYES = quality.wide_eyes
DRAWS = 4000


def evidence(key):
    mode = {"qc": "retinal_source_audit", "macular": "retinal_tortuosity_audit"}[key]
    result, proof = Path(f"{mode}.aggregate.json"), Path(f"{mode}.receipt.json")
    payload = receipt_payload(result, proof, mode)
    if payload["aggregate_only"] is not True:
        raise InputError("An earlier capture audit is missing.")
    return payload, digest(result), digest(proof)


def wide_eyes_with_td(paths):
    original = PLAIN_WIDE_EYES(paths)
    fields = list(REPLAY.values())
    names = [f"{field}_{eye}" for eye in EYES_SET for field in ("fundus_image", *fields)]
    table = pq.read_table(paths["wide"], columns=[*WIDE_KEY, *names]).to_pandas(ignore_metadata=True)
    pieces = []
    for eye in EYES_SET:
        mapping = {f"{field}_{eye}": field for field in ("fundus_image", *fields)}
        part = table[[*WIDE_KEY, *mapping]].rename(columns=mapping).assign(eye=eye)
        pieces.append(part)
    extra = pd.concat(pieces, ignore_index=True).drop_duplicates()
    link = [*WIDE_KEY, "eye", "fundus_image"]
    # Retain the actual stored pointer only as a join key. Distinct recaptures
    # can share the visit index. An unresolved conflict on the same pointer
    # contributes no target and makes its central/unknown participant-visit ineligible.
    extra["td_ambiguous"] = extra.duplicated(link, keep=False)
    extra.loc[extra["td_ambiguous"], fields] = np.nan
    extra = extra.drop_duplicates(subset=link)
    return original.merge(extra, on=link, how="left", validate="many_to_one")


def verified_labels(paths, prior_qc):
    with patch.object(quality, "wide_eyes", wide_eyes_with_td):
        wide, hits, audit = quality.source_links()
    if (audit["same_discrete_quality"] != audit["unique_capture_links"]
            or any(audit[key] != prior_qc[key] for key in ("by_stage_eye", "central_good", "unique_capture_links"))):
        raise InputError("The independent capture QA evidence has changed since the earlier audit.")
    table = pq.read_table(MACULAR, columns=["RegistrationCode", "Date", "Eye", "Name", *REPLAY])
    raw = quality.id_frame(table.to_pandas(ignore_metadata=True), "Name")
    key = [*quality.GROUP, "stem"]
    macular = quality.distinct(raw[[*key, *REPLAY]], key)
    hits = hits.merge(macular, on=key, how="left", validate="one_to_one", indicator="macular_source")
    selected = hits.loc[hits["view"].eq("central") & hits["Prediction"].eq(0)]
    counts, certified = {}, {}
    for source_field, stored_field in REPLAY.items():
        counts[stored_field], certified[stored_field] = {}, {}
        for stage in STAGES:
            counts[stored_field][stage] = {}
            for eye in EYES_SET:
                rows = selected.loc[selected["research_stage"].eq(stage) & selected["eye"].eq(eye)]
                old = rows[stored_field].to_numpy(dtype=float, na_value=np.nan)
                new = rows[source_field].to_numpy(dtype=float, na_value=np.nan)
                overlap = np.isfinite(old) & np.isfinite(new)
                equals = overlap & np.isclose(old, new, rtol=1e-10, atol=1e-12)
                counts[stored_field][stage][eye] = {
                    "central_good": len(rows),
                    "macular_capture_key_matched": int(rows["macular_source"].eq("both").sum()),
                    "finite_overlap": int(overlap.sum()),
                    "direct_equal": int(equals.sum()),
                    "numeric_disagreements": int((overlap & ~equals).sum()),
                }
            certified[stored_field][stage] = all(
                item["finite_overlap"] >= 100 and item["numeric_disagreements"] == 0
                for item in counts[stored_field][stage].values()
            )
            if not certified[stored_field][stage]:
                hits[source_field] = hits[source_field].mask(hits["research_stage"].eq(stage))
                # Preserve archive-side coverage diagnostics, but make the uncertified
                # stage unavailable to the supported cohort.
    visit_key = ["participant_id", "research_stage"]
    uncertain = wide["td_ambiguous"].fillna(True) & ~wide["view"].eq("nasal").fillna(False)
    excluded = wide.loc[uncertain, visit_key].drop_duplicates()
    excluded_keys = pd.MultiIndex.from_frame(excluded)
    clean_wide = wide.loc[~pd.MultiIndex.from_frame(wide[visit_key]).isin(excluded_keys)]
    clean_hits = hits.loc[~pd.MultiIndex.from_frame(hits[visit_key]).isin(excluded_keys)]
    values, binding = validated_captures(quality.metric_bound_captures(clean_wide, clean_hits, REPLAY), FIELDS)
    return wide, hits, values, binding, counts, certified, excluded


def by_wave(frame, stage):
    counts = {value: set(frame.loc[frame[stage].eq(value), "participant_id"]) for value in STAGES}
    return {**{key: len(people) for key, people in counts.items()},
            "both": len(counts[STAGES[0]] & counts[STAGES[1]])}


def run(pilot, eligibility=None, receipt=None):
    paths, hashes = source_snapshot()
    paths["macular"] = MACULAR
    hashes["macular"] = digest(MACULAR)
    qc, qc_sha, qc_receipt_sha = evidence("qc")
    macular_audit, mac_sha, mac_receipt_sha = evidence("macular")
    if (qc["source_sha256"] != {key: hashes[key] for key in quality.source_files()}
            or macular_audit["tables"][MACULAR.name]["sha256"] != hashes["macular"]):
        raise InputError("The frozen M0, M1, historical or full-field macular tables changed.")
    with (ROOT / DICTIONARY).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for field in REPLAY.values():
        for eye in EYES:
            records = [row for row in rows if row["tabular_field_name"] == f"{field}_{eye}"]
            if (len(records) != 1 or records[0]["units"].strip() != "density"
                    or records[0]["relative_location"] != "fundus.parquet"):
                raise InputError("The historical density field is unbound.")
    wide, hits, captures, binding, replay, certified, excluded = verified_labels(paths, qc["audit"])
    support = {
        "historical_archive": by_wave(wide, "research_stage"),
        "capture_grade_passes_six_plus_four": by_wave(hits, "research_stage"),
        "capture_grade_agrees_and_is_good_central": by_wave(
            hits.loc[hits["view"].eq("central") & hits["Prediction"].eq(0)], "research_stage"
        ),
        "capture_from_full_macula_by_participant_day_eye_and_name": by_wave(
            hits.loc[hits["macular_source"].eq("both")], "research_stage"
        ),
        "archive_ambiguous_visit_excluded": by_wave(excluded, "research_stage"),
        "exact_bilateral_before_time_guards": {
            task: by_wave(bilateral(captures, field, low, high)[0], "stage")
            for task, (field, low, high, _) in FIELDS.items()
        },
    }
    qt, _, _ = legacy_modules(pilot)
    demo, bmi_time = v1_demographics({"events": paths["routed_events"], "bmi": paths["routed_bmi"]}, qt)
    candidates, coverage = candidate_frames(list(FIELDS), captures, binding, demo, bmi_time, qt, FIELDS)
    for _, spec in candidates:
        spec["target_definition"] += (
            " Direct replay against full-field M3 Macular_Measurement without any M0 scale multiplication. "
            "RetiMap labels the pixel-grid score 1/pixels; no physical inverse-length calibration is assumed."
        )
        spec["source_route"] += "; Pheno/fundus/10k/M3/Macular_centred/Macular_Measurement.parquet"
    checks = [evaluate_task(frame, spec, preflight=True, draws=DRAWS) for frame, spec in candidates]
    result = {
        "scope": "Source-bound whole-field AutoMorph bilateral artery and vein tortuosity-density score",
        "contract": CONTRACT, "mode": "preflight", "preflight": True, "aggregate_only": True,
        "source_sha256": hashes, "source_audit_aggregate_sha256": qc_sha, "source_audit_receipt_sha256": qc_receipt_sha,
        "macular_audit_aggregate_sha256": mac_sha, "macular_audit_receipt_sha256": mac_receipt_sha,
        "unit_provenance": {
            "stored_dictionary": "density",
            "reported_convention": "1/pixels (RetiMap; a nominal pixel-grid convention)",
            "primary_reference": "https://doi.org/10.1016/j.jacbts.2026.101596",
            "upstream_code": "https://github.com/rmaphoh/AutoMorph/blob/9a953e5edfa419b454e9fb7b06235eb413828d05/M3_feature_whole_pic/retipy/retipy/tortuosity_measures.py#L290-L314",
        },
        "replay_by_stage_eye": replay, "stage_source_ready": certified, "longitudinal_support": support,
        "coverage": coverage, "tasks": checks,
    }
    if eligibility is not None:
        prior = receipt_payload(eligibility, receipt, "retinal_td_bound_eligibility")
        if prior != result:
            raise InputError("Source, capture replay or model eligibility changed after preflight.")
        result.update(mode="evaluation", preflight=False, eligibility_aggregate_sha256=digest(eligibility),
                      eligibility_receipt_sha256=digest(receipt))
        result["tasks"] = [evaluate_task(frame, spec, preflight=False, draws=DRAWS)
                           if check["status"] == "preflight_ready" else check
                           for (frame, spec), check in zip(candidates, checks)]
    if {key: digest(path) for key, path in paths.items()} != hashes:
        raise InputError("One of the verified input files changed.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eligibility", type=Path)
    parser.add_argument("--eligibility-receipt", type=Path)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID") or (args.eligibility is None) != (args.eligibility_receipt is None):
        parser.error("Submit on Weizmann, with matching custody evidence for score.")
    try:
        payload = run(args.pilot_dir.resolve(), args.eligibility, args.eligibility_receipt)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError, AttributeError, KeyError, TypeError, InputError) as error:
        frames = [f"{Path(frame.filename).name}:{frame.lineno}" for frame in traceback.extract_tb(error.__traceback__)
                  if Path(frame.filename).name in {"run_bound_td.py", "audit_quality.py", "run_bound_targets.py",
                                                   "run_non_cbc_matrix.py", "score_matrix.py"}]
        parser.error(f"Protected macular TD evaluation failed ({type(error).__name__}; {' > '.join(frames)}).")
