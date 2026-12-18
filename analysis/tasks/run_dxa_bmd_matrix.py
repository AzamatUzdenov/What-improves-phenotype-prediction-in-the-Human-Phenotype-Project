"""Check exact PhenoBench DXA labels and score locked discovery comparisons in the lab.

Sources: https://knowledgebase.pheno.ai/datasets/022-bone_density.html
https://knowledgebase.pheno.ai/data_format.html
https://knowledgebase.pheno.ai/datasets/006-hand_grip.html
The official task cards are recorded by spec_for. No participant output is written.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from run_chemistry_body_matrix import fingerprint, variants_for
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
from score_matrix import InputError

FEMORAL = "femoral_neck_bmd"
LUMBAR = "lumbar_spine_bmd"
NECK_MEAN = "femur_neck_mean_bmd"
NECK_SIDES = ["femur_left_neck_bmd", "femur_right_neck_bmd"]
SPINE = "spine_l1_l4_bmd"
GRIP = "bilateral_grip_kg"
GRIP_SIDES = ["hand_grip_strength_left", "hand_grip_strength_right"]
KEYS = [PERSON, "stage"]
INDEX = "array_index"
ACQUISITION = [*KEYS, INDEX]
DATE, TIMESTAMP = "collection_date", "collection_timestamp"
WINDOW = pd.Timedelta(days=30)
# If the two sides and the stored mean were each rounded to 0.001 g/cm²,
# the worst-case discrepancy is 0.001, including half-unit ties on both sides.
NECK_ROUNDING = 0.001 + 1e-9
EXPORT_MEAN_TOLERANCE = 1e-6
WAREHOUSE = ROOT.parent / "10K/warehouse"
STAGE_HELPER = Path(os.environ["LAB_LOADERS"]) / "helpers_10k.py"
FEMUR_WAREHOUSE = "dxa_femur.csv"
ISO_DATE = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
ISO_CLOCK = r"[ T][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?"
ISO_OFFSET = r"(?:Z|[+-][0-9]{2}:?[0-9]{2})"
SOURCE_ERRORS = (OSError, KeyError, TypeError, ValueError, ImportError)
RELEASES = {
    "current": {
        "bone": "bone_density/10k/bone_density.parquet",
        "events": "population/10k/events.parquet",
        "bmi": "anthropometrics/10k/anthropometrics.parquet",
        "grip": "hand_grip/10k/hand_grip.parquet",
    },
    "v1.2": {
        "bone": "v1.2/bone_density/bone_density.parquet",
        "events": "v1.2/events/events.parquet",
        "bmi": "v1.2/anthropometrics/anthropometrics.parquet",
        "grip": "v1.2/hand_grip/hand_grip.parquet",
    },
}


def local_day(values):
    return values.dt.tz_convert("Asia/Jerusalem").dt.normalize()


def parse_clock(values, qt, *, as_text, timestamp):
    if not as_text:
        parsed = qt.timestamp(values)
        return parsed, parsed.notna() & timestamp
    text = values.astype("string").str.strip()
    iso = text.str.fullmatch(ISO_DATE + f"(?:{ISO_CLOCK}{ISO_OFFSET}?)?", na=False)
    complete = text.str.fullmatch(ISO_DATE + ISO_CLOCK + ISO_OFFSET, na=False)
    # Offset-free text can carry a local date but cannot prove an intraday order.
    parsed = qt.timestamp(text.where(iso))
    precise = parsed.notna() & complete & timestamp
    return parsed.where(precise, local_day(parsed).dt.tz_convert("UTC")), precise


def read_acquisitions(path, fields, stages, qt):
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    required = [PERSON, "cohort", "research_stage", INDEX, *fields]
    if not set(required).issubset(schema.names):
        raise InputError("Expected HPP stage, participant, native array and exact value fields are required.")
    if not pa.types.is_integer(schema.field(INDEX).type):
        raise InputError("HPP array_index is required as a native integer field.")
    if any(not pa.types.is_floating(schema.field(field).type) for field in fields):
        raise InputError("Expected native floating-point measurement fields.")
    clock = [field for field in (TIMESTAMP, DATE) if field in schema.names]
    if not clock:
        raise InputError("A documented collection time/date is required.")
    clock_types = {field: schema.field(field).type for field in clock}
    clock_types = {field: kind.value_type if pa.types.is_dictionary(kind) else kind
                   for field, kind in clock_types.items()}
    is_text = {field: pa.types.is_string(kind) or pa.types.is_large_string(kind)
               for field, kind in clock_types.items()}
    unsupported = [field for field, kind in clock_types.items()
                   if not (is_text[field] or pa.types.is_date(kind) or pa.types.is_timestamp(kind))]
    if unsupported:
        # The v1.2 DXA export stores an entirely null timestamp column as double.
        # Only ignore unsupported fields after checking that they contain no times.
        empty_clocks = pq.read_table(path, columns=unsupported)
        if any(empty_clocks[field].null_count != len(empty_clocks) for field in unsupported):
            raise InputError("A populated collection clock has no supported timestamp or date encoding.")
        clock = [field for field in clock if field not in unsupported]
        if not clock:
            raise InputError("No documented collection clock remains.")
    frame = qt.read_pheno(path, [INDEX, *clock, *fields])
    frame = frame.loc[frame["stage"].isin(stages)].copy()
    unknown = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
    parsed = {field: parse_clock(frame[field], qt, as_text=is_text[field],
                                 timestamp=field == TIMESTAMP and not pa.types.is_date(clock_types[field]))
              for field in clock}
    clock_value, precise = parsed.get(TIMESTAMP, (unknown, False))
    date, _ = parsed.get(DATE, (unknown, False))
    disagree = clock_value.notna() & date.notna() & local_day(clock_value).ne(local_day(date))
    for field, parsed_values in ((TIMESTAMP, clock_value), (DATE, date)):
        if field in clock:
            present = frame[field].notna()
            if is_text[field]:
                present &= frame[field].astype("string").str.strip().ne("").fillna(False)
            disagree |= present & parsed_values.isna()
    frame["precise"] = precise
    frame["observed"] = clock_value.fillna(date).mask(disagree)
    return frame


def unambiguous(frame, fields):
    captures = frame[[*ACQUISITION, "observed", "precise", *fields]].drop_duplicates()
    missing_key = captures[INDEX].isna() | captures[INDEX].lt(0) | captures["observed"].isna()
    conflicts = captures.duplicated(ACQUISITION, keep=False)
    bad_groups = captures.loc[missing_key | conflicts, KEYS].drop_duplicates()
    clean = captures.merge(bad_groups.assign(ambiguous=True), on=KEYS, how="left", validate="many_to_one")
    return clean.loc[clean["ambiguous"].isna()].drop(columns="ambiguous"), {
        "excluded_stage_groups_with_undated_or_conflicting_acquisition": int(len(bad_groups)),
        "conflicting_native_array_rows": int(conflicts.sum()),
        "exact_duplicate_projected_rows_removed": int(len(frame) - len(captures)),
    }


def warehouse_pairs(warehouse, stage_helper, qt):
    from prepare_independent_hemoglobin import load_csv, trusted_constants

    # Historical DEXALoader sources side values from the LEFT and RIGHT rows.
    # It reads the upstream neck_mean_bmd from the RIGHT record only.
    stored = "neck_mean_bmd"
    tested = "tested_at"
    columns = ["side", "neck_bmd", stored, tested]
    data = load_csv(warehouse, FEMUR_WAREHOUSE, columns, trusted_constants(stage_helper), stage=True)
    data["stage"] = data["stage"].replace("baseline", V1)
    clocks, _ = parse_clock(data[tested], qt, as_text=True, timestamp=True)
    data["scan_day"] = local_day(clocks)
    undated = data.loc[data["scan_day"].isna(), KEYS].drop_duplicates()
    data = data.merge(undated.assign(undated_capture=True), on=KEYS, how="left", validate="many_to_one")
    data = data.loc[data["undated_capture"].isna() & data["scan_day"].notna()]
    keys = [*KEYS, "scan_day"]
    invalid_side = ~data["side"].isin(["LEFT", "RIGHT"])
    repeated_side = data.duplicated([*keys, "side"], keep=False)
    conflict = data.loc[invalid_side | repeated_side, keys].drop_duplicates()
    clean = data.merge(conflict.assign(conflict=True), on=keys, how="left", validate="many_to_one")
    clean = clean.loc[clean["conflict"].isna()].copy()
    clean[["neck_bmd", stored]] = clean[["neck_bmd", stored]].apply(pd.to_numeric, errors="coerce")
    left = clean.loc[clean["side"].eq("LEFT"), [*keys, "neck_bmd"]].rename(
        columns={"neck_bmd": "warehouse_left"},
    )
    right = clean.loc[clean["side"].eq("RIGHT"), [*keys, "neck_bmd", stored]].rename(
        columns={"neck_bmd": "warehouse_right", stored: "warehouse_mean"},
    )
    result = left.merge(right, on=keys, validate="one_to_one")
    return result, {
        "excluded_undated_participant_stages": int(len(undated)),
        "excluded_conflicting_participant_stage_days": int(len(conflict)),
        "dated_unique_bilateral_pairs": int(len(result)),
    }


def certified_femoral(attempts, pairs):
    multiple = attempts.duplicated(KEYS, keep=False)
    within = attempts[NECK_MEAN].between(0.01, 3)
    eligible = attempts.loc[~multiple & within].copy()
    sides = eligible[NECK_SIDES]
    sides_valid = (sides.gt(0) & np.isfinite(sides)).all(axis=1)
    native_difference = (eligible[NECK_MEAN] - sides.mean(axis=1, skipna=False)).abs()
    direct = eligible.loc[sides_valid & native_difference.le(NECK_ROUNDING)]
    candidates = eligible.loc[~sides_valid].copy()
    qc = {
        "multiple_nonfailed_acquisition_stage_groups_excluded": int(
            len(attempts.loc[multiple, KEYS].drop_duplicates())
        ),
        "scalar_in_range_but_bilateral_source_missing_or_invalid": int(len(candidates)),
        "scalar_in_range_with_usable_sides_but_mean_mismatch": int(
            (sides_valid & native_difference.gt(NECK_ROUNDING)).sum()
        ),
        "rounding_absolute_tolerance_g_cm2": NECK_ROUNDING,
        "certified_by_native_sides": int(len(direct)),
    }
    if pairs is None:
        return direct, qc
    candidates["scan_day"] = local_day(candidates["observed"])
    joined = candidates.merge(pairs, on=[*KEYS, "scan_day"], how="inner", validate="one_to_one")
    export_difference = (joined[NECK_MEAN] - joined["warehouse_mean"]).abs()
    mean_matches = export_difference.le(EXPORT_MEAN_TOLERANCE)
    warehouse_fields = ["warehouse_left", "warehouse_right"]
    both_warehouse = joined[warehouse_fields]
    usable = (both_warehouse.gt(0) & np.isfinite(both_warehouse)).all(axis=1)
    difference = (joined["warehouse_mean"] - both_warehouse.mean(axis=1, skipna=False)).abs()
    sides_match = pd.Series(True, index=joined.index)
    for native, external in zip(NECK_SIDES, warehouse_fields):
        sides_match &= joined[native].isna() | (joined[native] - joined[external]).abs().le(NECK_ROUNDING)
    imported = joined.loc[mean_matches & usable & difference.le(NECK_ROUNDING) & sides_match, direct.columns]
    qc.update({
        "matched_warehouse_participant_stage_scan_day": int(len(joined)),
        "warehouse_stored_mean_missing_or_discordant": int((~mean_matches).sum()),
        "warehouse_bilateral_values_invalid_or_arithmetic_discordant": int(
            (~(usable & difference.le(NECK_ROUNDING))).sum()
        ),
        "warehouse_against_recorded_native_side_discordant": int((~sides_match).sum()),
        "certified_by_warehouse_sides": int(len(imported)),
        "absolute_tolerance_between_stored_means_g_cm2": EXPORT_MEAN_TOLERANCE,
    })
    return pd.concat([direct, imported], ignore_index=True), qc


def bone_visits(frame, task, pairs=None):
    femoral = task == FEMORAL
    fields = [NECK_MEAN, *NECK_SIDES] if femoral else [SPINE]
    label = fields[0]
    if femoral:
        recorded = frame.loc[frame[fields].notna().any(axis=1)]
    else:
        # Include finite values even outside the range in the participant mean.
        recorded = frame.loc[np.isfinite(frame[label])]
    clean, qc = unambiguous(recorded, fields)
    qc.update({"projected_source_rows": int(len(frame)), "rows_with_recorded_fields": int(len(recorded))})
    if femoral:
        failed_scan = clean[label].eq(0)
        clean, evidence = certified_femoral(clean.loc[~failed_scan], pairs)
        qc.update({"zero_failed_scan_rows": int(failed_scan.sum()), **evidence})
    visits = clean.groupby(KEYS, as_index=False).agg(
        value=(label, "mean"), first=("observed", "min"), last=("observed", "max"),
        precise=("precise", "all"),
    )
    in_range = visits["value"].between(0.01, 3)
    qc["excluded_after_participant_stage_range_guard"] = int((~in_range).sum())
    visits = visits.loc[in_range]
    qc["certified_targets_by_visit"] = {stage: int(visits["stage"].eq(stage).sum()) for stage in (V1, V2)}
    qc["certified_targets_with_only_day_precision"] = int((~visits["precise"]).sum())
    return visits, qc


def grip_visits(frame):
    observed = frame.loc[frame[GRIP_SIDES].notna().any(axis=1)]
    clean, qc = unambiguous(observed, GRIP_SIDES)
    sides = clean[GRIP_SIDES]
    valid = sides.ge(1).all(axis=1) & sides.le(90).all(axis=1)
    clean = clean.loc[valid].assign(**{GRIP: sides.max(axis=1, skipna=False)})
    earliest = clean.groupby(KEYS)["observed"].transform("min")
    first = clean.loc[clean["observed"].eq(earliest)]
    tied = first.duplicated(KEYS, keep=False)
    grip = first.loc[~tied, [PERSON, "observed", GRIP]].rename(columns={"observed": "grip_time"})
    qc["tied_first_acquisition_stage_groups_excluded"] = int(len(first.loc[tied, KEYS].drop_duplicates()))
    qc["eligible_first_dated_bilateral_records"] = int(len(grip))
    return grip, qc


def aligned_grip(frame, grip, forecast):
    joined = frame.merge(grip, on=PERSON, how="left", validate="one_to_one")
    time = joined["grip_time"]
    within_window = (time - joined["anchor"]).abs().le(WINDOW)
    if forecast:
        within_window &= local_day(time).lt(local_day(joined["target_time"]))
        within_window &= ((time - joined["prior_start"]).abs().le(WINDOW)
                          & (time - joined["history_time"]).abs().le(WINDOW))
    return joined.assign(**{GRIP: joined[GRIP].where(within_window)})


def endpoint_run(task, forecast, release, paths, demo, bmi_time, qt, grip, grip_qc,
                 preflight, draws, pairs=None, warehouse_file=None):
    femoral = task == FEMORAL
    name = f"dxa_verified_{'v1_to_v2' if forecast else 'v1'}_{release}"
    fields = [NECK_MEAN, *NECK_SIDES] if femoral else [SPINE]
    data = read_acquisitions(paths["bone"], fields, [V1, V2] if forecast else [V1], qt)
    visits, qc = bone_visits(data, task, pairs)
    target_stage = V2 if forecast else V1
    if not qc["certified_targets_by_visit"][target_stage] or (forecast and not qc["certified_targets_by_visit"][V1]):
        return [{"task_id": task, "variant_id": name, "status": "source_definition_unverified", "cohort_qc": qc}]

    # Treat dates as days for all follow-up ordering when any contributing
    # acquisition has day precision only. This also protects mixed-format rows.
    axis = TIMESTAMP if visits["precise"].all() else DATE
    same, later = variants_for(visits, demo, BASE, axis, bmi_time, qt)
    cohort = later if forecast else same.rename(columns={"prior_start": "target_time"})
    description = (
        "Published upstream bilateral femoral-neck mean, 0.01–3 g/cm², verified against native sides or "
        "unique warehouse sides on matching participant, stage, local scan day and stored mean. "
        "One nonfailed dated acquisition with a native array index per stage." if femoral else
        "Recorded AP spine L1–L4 BMD, participant-stage mean over unambiguous finite acquisitions, "
        "followed by the 0.01–3 g/cm² range guard."
    )
    timing = (
        "Unique V1 event and ±30-day window for V1 BMI and history. Every V1 input precedes the earliest V2 target."
        if forecast else "V1 co-visit recovery. All contributing target acquisitions and V1 BMI within ±30 days of unique V1 event."
    )
    relation = "variant" if task == LUMBAR and forecast else "original_definition"
    results = []
    for with_grip in (False, True) if grip is not None else (False,):
        cols = [GRIP] if with_grip else []
        source_route = f"{paths['bone']}:{fields[0]}"
        if (warehouse_file is not None and qc.get("certified_by_warehouse_sides", 0)):
            source_route += f" + {warehouse_file}:tested_at,side,neck_bmd,neck_mean_bmd"
        if with_grip:
            source_route += f" + {paths['grip']}:{','.join(GRIP_SIDES)}"
        spec = spec_for(
            task, name + ("_grip" if with_grip else "_base"), description, source_route,
            "V1 to V2" if forecast else "V1 contemporaneous recovery", relation=relation,
            added=cols, history=forecast,
            time_policy=(
                timing if not with_grip else timing + (
                    " V1 grip within ±30 days of the V1 event and DXA, on a local day before V2."
                    if forecast else " V1 grip from the same ±30-day V1 visit window."
                )
            ),
        )
        spec["source_release"] = f"Weizmann Pheno {release} dated DXA export"
        scoring_frame = aligned_grip(cohort, grip, forecast) if with_grip else cohort
        results.append(assessed(scoring_frame, spec, preflight, draws, cohort_qc=qc,
                                grip_qc=grip_qc if with_grip else None,
                                label_binding="verified_scalar_and_acquisition_rules_on_retained_subset"))
    return results


def run(root, pilot, releases, tasks, preflight, draws, include_lumbar_forecast, with_grip,
        warehouse=WAREHOUSE, stage_helper=STAGE_HELPER):
    qt, _, _ = legacy_modules(pilot)
    results, snapshots, fingerprints, grip_routes = [], {}, {}, {}
    endpoints = [(task, task == FEMORAL) for task in tasks]
    if LUMBAR in tasks and include_lumbar_forecast:
        endpoints.append((LUMBAR, True))
    pairs, pair_route = None, {"status": "not_requested"}
    warehouse_file = warehouse / FEMUR_WAREHOUSE
    if FEMORAL in tasks:
        try:
            watched = [fingerprint(path, qt, fingerprints, snapshots)
                       for path in (warehouse_file, stage_helper)]
            if not all(watched):
                raise InputError("Warehouse sides or stage convention unavailable.")
            pairs, pair_qc = warehouse_pairs(warehouse, stage_helper, qt)
            pair_route = {"status": "checked", **pair_qc}
        except SOURCE_ERRORS as error:
            pair_route = {"status": "warehouse_corroboration_unavailable", "error_type": type(error).__name__}
    for release in releases:
        paths = {name: root / path for name, path in RELEASES[release].items()}
        ready = {key for key in paths if (with_grip or key != "grip")
                 and fingerprint(paths[key], qt, fingerprints, snapshots)}
        try:
            if not {"bone", "events", "bmi"}.issubset(ready):
                raise InputError("Required DXA, demographics or BMI source unavailable in this release.")
            demo, bmi_time = v1_demographics(paths, qt)
        except SOURCE_ERRORS as error:
            results.extend(safe_failure(task, f"dxa_{release}_{'followup' if forecast else 'baseline'}", error)
                           for task, forecast in endpoints)
            continue
        grip, grip_qc = None, None
        if with_grip:
            try:
                if "grip" not in ready:
                    raise InputError("Matching-release grip source unavailable.")
                grip, grip_qc = grip_visits(read_acquisitions(paths["grip"], GRIP_SIDES, [V1], qt))
                grip_routes[release] = {"status": "checked", **grip_qc}
            except SOURCE_ERRORS as error:
                grip_routes[release] = {"status": "grip_unavailable", "error_type": type(error).__name__}
        for task, forecast in endpoints:
            try:
                evidence = {"pairs": pairs, "warehouse_file": warehouse_file} if task == FEMORAL else {}
                results.extend(endpoint_run(task, forecast, release, paths, demo, bmi_time, qt, grip,
                                            grip_qc, preflight, draws, **evidence))
            except SOURCE_ERRORS as error:
                results.append(safe_failure(task, f"dxa_{release}_{'followup' if forecast else 'baseline'}", error))
    for path, before in snapshots.items():
        stat = path.stat()
        if before != (stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino):
            raise InputError("A protected input changed during DXA evaluation.")
    return {
        "mode": "eligibility" if preflight else "evaluation", "aggregate_only": True,
        "source_scope": "Release-specific exact labels on verified support, using the common discovery split.",
        "split_namespace": NAMESPACE, "sources": {str(path): values for path, values in fingerprints.items()},
        "grip_routes": grip_routes, "femoral_warehouse_side_corroboration": pair_route,
        "status_counts": dict(Counter(row["status"] for row in results)),
        "tasks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--warehouse", type=Path, default=WAREHOUSE)
    parser.add_argument("--stage-helper", type=Path, default=STAGE_HELPER)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--release", action="append", choices=RELEASES)
    parser.add_argument("--task", action="append", choices=[FEMORAL, LUMBAR])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--include-lumbar-forecast", action="store_true")
    parser.add_argument("--without-grip", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized laboratory SGE compute node.")
    os.umask(0o077)
    try:
        result = run(args.pheno_root, args.pilot_dir, list(dict.fromkeys(args.release or RELEASES)),
                     list(dict.fromkeys(args.task or [FEMORAL, LUMBAR])), args.preflight, args.draws,
                     args.include_lumbar_forecast, not args.without_grip, args.warehouse, args.stage_helper)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except SOURCE_ERRORS:
        parser.error("Laboratory source or score contract failed. No participant data emitted.")


if __name__ == "__main__":
    main()
