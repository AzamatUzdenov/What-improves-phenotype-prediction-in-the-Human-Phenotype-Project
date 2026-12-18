"""Weizmann adapters for ECG, sitting/standing BP, sensor glucose and sleep.

Read lab source tables and construct scalar inputs in memory. Export aggregate
coverage and score_matrix results only. Use granted lab compute nodes.
"""

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import score_matrix
from score_matrix import InputError, evaluate_task

PERSON = "participant_id"
V1, V2 = "00_00_visit", "02_00_visit"
BASE = ["age", "sex", "bmi"]
NAMESPACE = "phenobench-90-20261202-discovery-v1"
PUBLISHED = "https://github.com/galsapir/phenobench-benchmark/blob/d6f1f7df32186bd38895d2b5bdaea631c173e3dc/task-cards"
ROOT = Path(os.environ["HPP_ROOT"])
PHENO = {
    "ecg": "ecg/10k/ecg_main.parquet",
    "pressure": "blood_pressure/10k/blood_pressure.parquet",
    "sleep": "sleep/10k/main.parquet",
    "events": "population/10k/events.parquet",
    "bmi": "anthropometrics/10k/anthropometrics.parquet",
    "iglu": "cgm/10k/iglu.parquet",
    "sessions": "cgm/10k/main_cgm.parquet",
    "cgm_daily": "cgm/10k/iglu_daily.parquet",
    "hmo": "v1.2/blood_tests/blood_tests.parquet",
    "dxa": "body_composition/10k/body_composition.parquet",
}


@dataclass(frozen=True)
class Endpoint:
    family: str
    fields: tuple
    low: float
    high: float
    unit: str
    rule: str = "visit_mean"


ENDPOINTS = {
    "qtc": Endpoint("ecg", ("qtc_ms",), 300, 650, "ms"),
    "qt_interval": Endpoint("ecg", ("qt_ms",), 200, 700, "ms"),
    "pr_interval": Endpoint("ecg", ("pr_ms",), 50, 400, "ms"),
    "qrs_duration": Endpoint("ecg", ("qrs_ms",), 50, 250, "ms"),
    "resting_hr": Endpoint("ecg", ("hr_bpm",), 30, 130, "bpm"),
    "sbp": Endpoint("pressure", (
        "sitting_blood_pressure_systolic", "sitting_second_blood_pressure_systolic",
    ), 60, 300, "mmHg", "available_sitting_mean"),
    "dbp": Endpoint("pressure", ("sitting_blood_pressure_diastolic",), 10, 180, "mmHg"),
    "orthostatic_sbp_drop_1min": Endpoint("pressure", (
        "lying_blood_pressure_systolic", "standing_one_min_blood_pressure_systolic",
    ), -200, 200, "mmHg", "orthostatic_difference"),
    "sleep_efficiency": Endpoint("sleep", ("sleep_efficiency", "ahi"), 50, 100, "%", "valid_sleep_nights"),
    "total_sleep_time": Endpoint("sleep", ("total_sleep_time", "ahi"), 2, 12, "h", "valid_sleep_hours"),
    "ahi": Endpoint("sleep", ("ahi",), 0, 200, "events/hour", "valid_sleep_nights"),
    "minimum_nocturnal_spo2": Endpoint(
        "sleep", ("saturation_min_value", "ahi", "quality_score_spo2"),
        50, 100, "%", "valid_sleep_spo2",
    ),
    "odi": Endpoint(
        "sleep", ("odi", "ahi", "quality_score_spo2", "quality_score_pat"),
        0, 200, "events/hour", "valid_sleep_odi",
    ),
    "cgm_mean_glucose": Endpoint("iglu", ("cgm_mean",), 40, 500, "mg/dL", "valid_cgm_connections"),
    "cgm_coefficient_of_variation": Endpoint("iglu", ("cgm_cv",), 0, 100, "%", "valid_cgm_connections"),
    "cgm_time_in_range_70_180": Endpoint("iglu", ("cgm_in_range_70_180",), 0, 100, "%", "valid_cgm_connections"),
}
LABEL_RULES = {
    "visit_mean": "participant-stage mean from finite source readings",
    "available_sitting_mean": "row-wise mean of available sitting values, then retain an unambiguous participant-stage result",
    "both_sitting_mean": "row-wise mean requiring two real sitting values, then retain an unambiguous participant-stage result",
    "orthostatic_difference": "lying minus standing one-minute SBP with both source readings 20–300, then participant-stage mean",
    "valid_sleep_nights": "within-stage valid-night mean, AHI non-null",
    "valid_sleep_hours": "within-stage valid-night mean after seconds to hours, AHI non-null",
    "valid_sleep_spo2": "mean nighttime nadir after standard QC, with SpO2 quality at least 25",
    "valid_sleep_odi": "mean precomputed WatchPAT ODI after standard QC, with SpO2 and PAT quality at least 25",
    "valid_cgm_connections": "valid upstream iGLU connection summaries, then participant-stage mean",
}
SUPPLEMENTARY = {
    "cgm_mean_glucose": ("same_visit_v1_dxa_hmo", {"iglu", "sessions", "hmo", "dxa"}),
    "cgm_time_in_range_70_180": ("tir_days_7_10_context_length", {"cgm_daily"}),
    "hba1c": ("hmo_retrospective_six_day_cgm", {"hmo", "cgm_daily"}),
}
SOURCE_ERRORS = (OSError, KeyError, TypeError, ValueError, ImportError)


def legacy_modules(pilot):
    import run_glycemic as gly
    import run_independent_qtc as qt
    import run_tir_followup as tir

    if any(Path(m.__file__).resolve().parent != pilot.resolve() for m in (qt, gly, tir)):
        raise InputError("Expected the study modules in the declared directory.")
    return qt, gly, tir


def measurement_values(frame, endpoint):
    first = endpoint.fields[0]
    if endpoint.rule in {"available_sitting_mean", "both_sitting_mean"}:
        pair = frame[list(endpoint.fields)]
        values = pair.mean(axis=1)
        if endpoint.rule == "both_sitting_mean":
            values = values.where(pair.notna().all(axis=1))
        return values.where(values.between(endpoint.low, endpoint.high))
    if endpoint.rule == "orthostatic_difference":
        left, right = (frame[field] for field in endpoint.fields)
        return (left - right).where(left.between(20, 300) & right.between(20, 300))
    values = frame[first]
    if endpoint.family == "sleep":
        values = values.where(frame["ahi"].notna())
        if endpoint.rule == "valid_sleep_hours":
            values = values / 3600
        if endpoint.rule in {"valid_sleep_spo2", "valid_sleep_odi"}:
            values = values.where(frame["quality_score_spo2"].ge(25))
        if endpoint.rule == "valid_sleep_odi":
            values = values.where(frame["quality_score_pat"].ge(25))
    return values


def visit_table(path, endpoint, qt):
    time_field = qt.pheno_collection_column(path, None)
    fields = list(dict.fromkeys(endpoint.fields + (time_field,)))
    data = qt.read_pheno(path, fields)
    data = data.loc[data["stage"].isin([V1, V2])].copy()
    numeric = list(endpoint.fields)
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    data[numeric] = data[numeric].where(np.isfinite(data[numeric]))
    data["value"] = measurement_values(data, endpoint)
    data["observed"] = qt.timestamp(data[time_field])
    keys = [PERSON, "stage"]
    undated = data.loc[data["value"].notna() & data["observed"].isna(), keys].drop_duplicates()
    undated["has_undated_eligible_measurement"] = True
    fields = list(dict.fromkeys(keys + ["observed", "value"] + numeric))
    dated = data.loc[data["value"].notna() & data["observed"].notna(), fields].drop_duplicates()
    if endpoint.family == "pressure" and endpoint.rule.endswith("sitting_mean"):
        pair = dated.groupby(keys + numeric, as_index=False, dropna=False).agg(
            value=("value", "first"), first=("observed", "min"), last=("observed", "max"),
        )
        collapsed = pair.loc[~pair.duplicated(keys, keep=False)]
    else:
        # Preserve repeated dated source readings, without adding exact duplicates.
        collapsed = dated.groupby(keys, as_index=False).agg(
            value=("value", "mean"), first=("observed", "min"), last=("observed", "max"),
        )
    available = collapsed["value"].between(endpoint.low, endpoint.high)
    collapsed = collapsed.loc[available].merge(undated, on=keys, how="left", validate="one_to_one")
    retained = collapsed.loc[collapsed["has_undated_eligible_measurement"].isna(), keys + ["value", "first", "last"]]
    return retained, time_field, {
        "eligible_stage_source_rows": int(len(data)),
        "participant_stage_groups_with_eligible_undated_measurement": int(len(undated)),
        "dated_visit_targets": {stage: int(retained["stage"].eq(stage).sum()) for stage in (V1, V2)},
    }


def v1_demographics(paths, qt):
    event = qt.read_pheno(paths["events"], ["research_stage_date", "age_at_research_stage", "sex"])
    event = event.loc[event["stage"].eq(V1)].rename(columns={"age_at_research_stage": "age"})
    event["anchor"] = qt.timestamp(event["research_stage_date"])
    event["age"] = pd.to_numeric(event["age"], errors="coerce").where(lambda v: v.between(18, 100))
    event["sex"] = event["sex"].astype("string").str.strip().replace("", pd.NA)
    event = qt.stable_rows(event, ["anchor", "age", "sex"])
    bmi_time_field = qt.pheno_collection_column(paths["bmi"], None)
    bmi = qt.read_pheno(paths["bmi"], [bmi_time_field, "bmi"])
    bmi = bmi.loc[bmi["stage"].eq(V1)].copy()
    bmi["bmi_time"] = qt.timestamp(bmi[bmi_time_field])
    bmi["bmi"] = pd.to_numeric(bmi["bmi"], errors="coerce")
    bmi = bmi.loc[bmi["bmi"].between(10, 100) & bmi["bmi_time"].notna()]
    bmi = bmi[[PERSON, "bmi", "bmi_time"]].merge(
        event[[PERSON, "anchor"]], on=PERSON, validate="many_to_one",
    )
    bmi["lag"] = (bmi["bmi_time"] - bmi["anchor"]).abs()
    bmi = bmi.loc[bmi["lag"].le(pd.Timedelta(days=30))]
    nearest = bmi["lag"].eq(bmi.groupby(PERSON)["lag"].transform("min"))
    stable = qt.stable_rows(bmi.loc[nearest], ["bmi", "bmi_time"])
    return event.merge(stable, on=PERSON, how="left", validate="one_to_one"), bmi_time_field


def joined_visit_variants(visits, demographics, timestamp_field, bmi_time_field, qt):
    earlier = visits.loc[visits["stage"].eq(V1)].rename(
        columns={"value": "prior", "first": "prior_first", "last": "history_time"},
    )
    same = earlier.rename(columns={"prior": "target", "prior_first": "target_time"}).merge(
        demographics, on=PERSON, how="left", validate="one_to_one",
    )
    # This is explicitly a contemporaneous recovery; the visit BMI can be measured
    # elsewhere in its predeclared visit window, rather than before an instant.
    same_visit = (same["target_time"] - same["anchor"]).abs().le(pd.Timedelta(days=30))
    same.loc[~same_visit, BASE] = np.nan

    later = visits.loc[visits["stage"].eq(V2)].rename(columns={"value": "target", "first": "target_time"})
    later = later[[PERSON, "target", "target_time"]].merge(
        demographics, on=PERSON, how="left", validate="one_to_one",
    )
    later = later.merge(
        earlier[[PERSON, "prior", "prior_first", "history_time"]], on=PERSON, how="left", validate="one_to_one",
    )
    day_precision = "collection_date" in (timestamp_field, bmi_time_field)
    prior_ok = qt.before_followup(later["history_time"], later["target_time"], date_only=day_precision)
    demo_ok = qt.before_followup(later["anchor"], later["target_time"], date_only=True)
    bmi_ok = qt.before_followup(later["bmi_time"], later["target_time"], date_only=day_precision)
    near_v1 = (later["prior_first"] - later["anchor"]).abs().le(pd.Timedelta(days=30))
    later.loc[~(demo_ok & bmi_ok), BASE] = np.nan
    later.loc[~(prior_ok & near_v1), "prior"] = np.nan
    return same, later


def spec_for(task, variant, description, source, horizon, *, relation="original_definition",
             base=BASE, added=(), history=False, time_policy):
    spec = {
        "task_id": task, "variant_id": variant, "kind": "regression",
        "target_definition": description,
        "source_release": "live Weizmann Pheno/10k snapshot; HMO V1.2 where explicitly named",
        "source_route": source,
        "reference_track": f"{PUBLISHED}/{task}.md",
        "prediction_horizon": horizon,
        "relation_to_original": relation,
        "feature_time_policy": time_policy,
        "baseline_features": list(base),
        "categorical_features": ["sex"] if "sex" in base or "sex" in added else [],
        "added_features": list(added),
        "split_namespace": NAMESPACE,
        "allow_hash_split": True,
        "prior_exposure": "common project discovery split; HPP may overlap previously examined tasks",
    }
    if history:
        spec["history"] = {
            "features": ["prior"], "time_column": "history_time",
            "target_time_column": "target_time", "carry_column": "prior",
        }
    return spec


def cgm_visit(gly, endpoint):
    if endpoint.fields == ("cgm_mean",):
        return gly.cgm_target()
    field = endpoint.fields[0]
    keys = [PERSON, "connection_id"]
    cgm = gly.read("iglu", ["connection_id", field])
    cgm[field] = pd.to_numeric(cgm[field], errors="coerce")
    cgm = cgm.loc[cgm[field].between(endpoint.low, endpoint.high), keys + [field]].dropna().drop_duplicates()
    cgm = cgm.loc[~cgm.duplicated(keys, keep=False)]
    sessions = gly.read("sessions", ["connection_id", "cgm_first_date", "cgm_last_date"])
    first = gly.to_day(sessions["cgm_first_date"])
    last = gly.to_day(sessions["cgm_last_date"])
    eligible = sessions.loc[first.lt(last), keys].drop_duplicates()
    linked = cgm.merge(eligible, on=keys, validate="one_to_one")
    return linked.groupby(PERSON)[field].mean().rename("target").reset_index()


def assessed(frame, spec, preflight, draws, **details):
    result = evaluate_task(frame, spec, preflight=preflight, draws=draws)
    return {**result, **details}


def base_variant_ids(endpoint):
    names = ("same_visit_v1",) if endpoint.family == "iglu" else ("same_visit_v1", "v1_to_v2")
    return tuple(f"{name}_both_readings" for name in names) if endpoint.rule == "both_sitting_mean" else names


def plain_task(task, endpoint, paths, qt, gly, demo, bmi_time, preflight, draws):
    route = PHENO[endpoint.family] + ":" + ",".join(endpoint.fields)
    label = f"{LABEL_RULES[endpoint.rule]}, {endpoint.low:g}–{endpoint.high:g} {endpoint.unit}"
    if endpoint.family == "iglu":
        cohort = cgm_visit(gly, endpoint).merge(demo, on=PERSON, how="left", validate="one_to_one")
        spec = spec_for(task, "same_visit_v1", label, route + " + " + PHENO["sessions"],
                        "V1 contemporaneous recovery", time_policy="V1 age, sex and BMI; no CGM-derived inputs")
        return [assessed(cohort, spec, preflight, draws)]

    visits, time_field, qc = visit_table(paths[endpoint.family], endpoint, qt)
    current, next_visit = joined_visit_variants(visits, demo, time_field, bmi_time, qt)
    variants = (
        (current, False, "V1 contemporaneous recovery", "V1 visit-window demographics"),
        (next_visit, True, "V1 to V2", "V1 measurements strictly before the first eligible V2 measurement"),
    )
    results = []
    for variant, (frame, past, horizon, window) in zip(base_variant_ids(endpoint), variants):
        new_horizon = past and task in {"ahi", "resting_hr", "sbp"}
        relation = "variant" if endpoint.rule == "both_sitting_mean" or new_horizon else "original_definition"
        spec = spec_for(task, variant, label, route, horizon, relation=relation, history=past, time_policy=window)
        try:
            results.append(assessed(frame, spec, preflight, draws, cohort_qc=qc, source_time_column=time_field))
        except SOURCE_ERRORS as error:
            results.append({**safe_failure(task, variant, error), "cohort_qc": qc})
    return results


def supplemental(task, gly, tir, preflight, draws):
    contemporaneous = "V1 visit-window demographics and retrospective co-visit measurements"
    if task == "cgm_mean_glucose":
        frame, counts, _, _ = gly.create_mean_cohort(gly.demographics(), require_complete=False)
        spec = spec_for(task, "same_visit_v1_dxa_hmo", "V1 mean glucose over valid iGLU connections (mg/dL)",
                        "cgm/10k/iglu.parquet:cgm_mean + HMO V1.2 glucose and V1 DXA",
                        "V1 contemporaneous recovery", added=[gly.GLUCOSE] + gly.DXA, time_policy=contemporaneous)
        return assessed(frame, spec, preflight, draws, source_coverage=counts)
    if task == "cgm_time_in_range_70_180":
        frame, counts, arms, _ = tir.prepare(4, include_reserved=True)
        short = [field for field in arms.get("daily_2_days", []) if field not in BASE]
        long = [field for field in arms.get("daily_6_days", []) if field not in BASE]
        if frame.empty or not short or not set(short).issubset(long):
            raise InputError("No verified same-connection day 5–6 and 1–6 predictor windows.")
        if "people_with_baseline_demographics_excluding_prior_test" in counts:
            counts["people_with_baseline_demographics_including_prior_test"] = counts.pop(
                "people_with_baseline_demographics_excluding_prior_test"
            )
        added = [field for field in long if field not in short]
        spec = spec_for(task, "tir_days_7_10_context_length",
                        "Within-one-connection mean daily time in range 70–180 mg/dL on inner days 7–10",
                        PHENO["cgm_daily"], "V1 connection days 1–6 to 7–10", relation="variant", base=short, added=added,
                        time_policy=("Recent daily days 5–6 versus matched days 1–6, each strictly before days 7–10. "
                                     "Earlier cohort eligibility reused; demographic values are excluded."))
        return assessed(frame, spec, preflight, draws, source_coverage=counts)
    frame, counts, arms, _ = gly.create_hba1c_cohort(gly.demographics(), gly.DATE)
    spec = spec_for("hba1c", "hmo_retrospective_six_day_cgm",
                    "HMO HbA1c 3–15%, unique closest valid measurement within ±30 days of V1 anchor",
                    PHENO["hmo"] + ":" + gly.HBA1C + " + " + PHENO["cgm_daily"],
                    "V1 retrospective recovery of HMO HbA1c label", relation="variant",
                    added=[field for field in arms["daily_6_days"] if field not in BASE],
                    time_policy="Retrospective recovery after inputs are available. CGM may follow label collection; no prospective claim.")
    return assessed(frame, spec, preflight, draws, source_coverage=counts)


def safe_failure(task, scope, error):
    result = {"task_id": task, "variant_id": scope, "status": "source_or_contract_unavailable",
              "error_type": type(error).__name__}
    if isinstance(error, InputError):
        result["reason"] = str(error)
    return result


def run(pheno_root, pilot, only, preflight, draws):
    qt, gly, tir = legacy_modules(pilot)
    gly.PHENO = pheno_root
    paths = {name: pheno_root / path for name, path in PHENO.items()}
    selected = set(only) if only else set(ENDPOINTS) | {"hba1c"}
    shared = {"events", "bmi"}
    needed = shared | {endpoint.family for task, endpoint in ENDPOINTS.items() if task in selected}
    if "iglu" in needed:
        needed.add("sessions")
    for task, (_, sources) in SUPPLEMENTARY.items():
        if task in selected:
            needed.update(sources)
    fingerprints, snapshots = {}, {}
    for name in sorted(needed):
        try:
            fingerprints[name], snapshots[name] = qt.source_fingerprint(paths[name])
        except (OSError, TypeError, ValueError) as error:
            fingerprints[name] = {"status": "source_unavailable", "error_type": type(error).__name__}

    def verified(sources):
        if not sources.issubset(snapshots):
            raise InputError("A declared lab input could not be fingerprinted.")

    verified(shared)
    demo, bmi_time = v1_demographics(paths, qt)
    results = []
    endpoints = list(ENDPOINTS.items())
    old = ENDPOINTS["sbp"]
    both = Endpoint(old.family, old.fields, old.low, old.high, old.unit, "both_sitting_mean")
    endpoints.append(("sbp", both))
    for task, endpoint in endpoints:
        if task not in selected:
            continue
        try:
            inputs = {"iglu", "sessions"} if endpoint.family == "iglu" else {endpoint.family}
            verified(inputs)
            results.extend(plain_task(task, endpoint, paths, qt, gly, demo, bmi_time, preflight, draws))
        except SOURCE_ERRORS as error:
            for variant in base_variant_ids(endpoint):
                results.append({
                    **safe_failure(task, variant, error),
                    "required_source": PHENO[endpoint.family],
                    "required_fields": list(endpoint.fields),
                })
    for task, (variant, sources) in SUPPLEMENTARY.items():
        if task in selected:
            try:
                verified(sources)
                results.append(supplemental(task, gly, tir, preflight, draws))
            except SOURCE_ERRORS as error:
                results.append(safe_failure(task, variant, error))

    for name, previous in snapshots.items():
        observed = paths[name].stat()
        current = (observed.st_size, observed.st_mtime_ns, observed.st_dev, observed.st_ino)
        if previous != current:
            raise InputError("A fingerprinted lab source changed during preflight or evaluation.")
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "scope": "Weizmann HPP scalar endpoints, independent runner and project discovery split",
        "selected_task_count": len(selected),
        "sources": fingerprints,
        "code": {
            Path(path).name: qt.source_fingerprint(Path(path))[0]["sha256"]
            for path in (
                __file__, score_matrix.__file__, qt.__file__, gly.__file__, tir.__file__,
                pilot / "prepare_independent_hemoglobin.py",
            )
        },
        "aggregate_only": True,
        "status_counts": dict(Counter(item["status"] for item in results)),
        "tasks": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--pilot-dir", type=Path, required=True, help="Previously reviewed pilot code directory.")
    parser.add_argument("--task", action="append", choices=sorted(set(ENDPOINTS) | {"hba1c"}))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    try:
        result = run(args.pheno_root, args.pilot_dir, args.task, args.preflight, args.draws)
        payload = json.dumps(result, allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, KeyError, TypeError, ValueError, ImportError):
        parser.error("Cluster source or evaluation contract failed. No person-level values were emitted.")


if __name__ == "__main__":
    main()
