"""V1 CGM summary duration by representation for three timed HPP V2 outcomes."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

import hpp.chemistry_body as body
import methods.scoring as score_matrix
from evaluation import assess
from hpp.scalar import (
    BASE,
    ENDPOINTS,
    NAMESPACE,
    PERSON,
    PHENO,
    ROOT,
    V1,
    V2,
    legacy_modules,
    visit_table,
)
from methods.cohorts import split_assignment
from methods.models import fit_arm

WORK = Path(__file__).resolve().parent

VARIANT = "v1_cgm_to_v2_duration_by_representation"
PRIMARY = "older_by_representation"
MINIMUM = 80
SEED = 20261202
DRAWS = 4000
MARGIN = 0.02
REGIONS = ("train", "validation", "test")
LOCAL = "Asia/Jerusalem"
CBC_FIELD = "hgb"
CBC_TIME = "tested_at"
CBC_LOW, CBC_HIGH, CBC_UNIT = 5, 25, "g/dL"
SESSION_START = "cgm_first_date"
CONNECTION_KEYS = [PERSON, "connection_id"]
TASKS = ("qtc", "waist", "hemoglobin")
REQUIRED_TIME = "collection_timestamp"


def local_day(instants):
    return instants.dt.tz_convert(LOCAL).dt.tz_localize(None).dt.normalize()


def normalized_connections(table):
    table["connection_id"] = table["connection_id"].astype("string").str.strip().replace("", pd.NA)
    return table.dropna(subset=CONNECTION_KEYS)


def v1_events(path, qt):
    event = qt.read_pheno(path, ["research_stage_date", "age_at_research_stage", "sex"])
    event = event.loc[event["stage"].eq(V1)].rename(columns={"age_at_research_stage": "age"})
    event["anchor"] = local_day(qt.timestamp(event["research_stage_date"]))
    event["age"] = pd.to_numeric(event["age"], errors="coerce").where(lambda age: age.between(18, 100))
    event["sex"] = event["sex"].astype("string").str.strip().replace("", pd.NA)
    return qt.stable_rows(event, ["anchor", "age", "sex"])


def input_window(gly, qt, events, fields):
    day = normalized_connections(gly.read("daily", ["connection_id", gly.DATE, *fields]))
    day["input_day"] = local_day(qt.timestamp(day[gly.DATE]))
    day[fields] = day[fields].apply(pd.to_numeric, errors="coerce")
    valid = (day[fields[0]].between(40, 500) & day[fields[1]].between(0, 200)
             & day[fields[2]].between(0, 100))
    day = day.loc[valid, CONNECTION_KEYS + ["input_day", *fields]].dropna().drop_duplicates()
    day = day.loc[~day.duplicated(CONNECTION_KEYS + ["input_day"], keep=False)]

    sessions = normalized_connections(gly.read("sessions", ["connection_id", SESSION_START]))
    sessions["started"] = local_day(qt.timestamp(sessions[SESSION_START]))
    sessions = sessions[CONNECTION_KEYS + ["started"]].drop_duplicates()
    sessions = sessions.loc[~sessions.duplicated(CONNECTION_KEYS, keep=False)].dropna()
    day = day.merge(sessions, on=CONNECTION_KEYS, validate="many_to_one")
    day = day.loc[day["input_day"].gt(day["started"])].sort_values(CONNECTION_KEYS + ["input_day"]).copy()
    discontinuity = day.groupby(CONNECTION_KEYS)["input_day"].diff().dt.days.ne(1)
    day["run"] = discontinuity.groupby([day[key] for key in CONNECTION_KEYS]).cumsum()
    keys = CONNECTION_KEYS + ["run"]
    day["day_number"] = day.groupby(keys).cumcount() + 1
    ends = day.loc[day["day_number"].eq(6), keys + ["input_day"]].rename(
        columns={"input_day": "last_input_day"},
    )
    ends = ends.merge(events, on=PERSON, validate="many_to_one")
    start = ends["last_input_day"] - pd.Timedelta(days=5)
    within_v1 = (start - ends["anchor"]).abs().dt.days.le(45)
    before_cutoff = ends["anchor"].le(ends["last_input_day"])
    ends = ends.loc[within_v1 & before_cutoff]
    ends = ends.sort_values([PERSON, "last_input_day", "connection_id"]).drop_duplicates(PERSON)

    chosen = day.loc[day["day_number"].le(6)].merge(ends[keys], on=keys, validate="many_to_one")
    seq = chosen.pivot(index=PERSON, columns="day_number", values=fields)
    seq = seq.reindex(columns=pd.MultiIndex.from_product([fields, range(1, 7)]))
    seq.columns = [f"{field}_{number}" for field, number in seq.columns]
    return ends[[PERSON, "anchor", "last_input_day", "age", "sex"]].merge(
        seq, on=PERSON, validate="one_to_one",
    )


def join_pre_cutoff_bmi(window, path, qt):
    field = qt.pheno_collection_column(path, REQUIRED_TIME)
    bmi = qt.read_pheno(path, [field, "bmi"])
    bmi = bmi.loc[bmi["stage"].eq(V1)].copy()
    bmi["observed"] = qt.timestamp(bmi[field])
    bmi["bmi"] = pd.to_numeric(bmi["bmi"], errors="coerce")
    bmi = bmi.loc[bmi["bmi"].between(10, 100) & bmi["observed"].notna(), [PERSON, "bmi", "observed"]]
    bmi = bmi.merge(window[[PERSON, "anchor", "last_input_day"]], on=PERSON, validate="many_to_one")
    observed_day = local_day(bmi["observed"])
    bmi["distance"] = (observed_day - bmi["anchor"]).abs().dt.days
    bmi = bmi.loc[observed_day.le(bmi["last_input_day"]) & bmi["distance"].le(30)]
    best = bmi.groupby(PERSON)["distance"].transform("min")
    stable = qt.stable_rows(bmi.loc[bmi["distance"].eq(best)], ["bmi", "observed"])
    return window.merge(stable[[PERSON, "bmi"]], on=PERSON, validate="one_to_one")


def cbc_v2(warehouse, helper, qt):
    from hpp.cbc import visits
    from hpp.warehouse import load_csv, trusted_constants

    cbc = load_csv(warehouse, "cbc.csv", [CBC_FIELD, CBC_TIME], trusted_constants(helper), stage=True)
    cbc = cbc.loc[cbc["stage"].eq(V2)].copy()
    cbc["observed"] = qt.timestamp(cbc[CBC_TIME])
    valid = pd.to_numeric(cbc[CBC_FIELD], errors="coerce").between(CBC_LOW, CBC_HIGH)
    undated = cbc.loc[valid & cbc["observed"].isna(), PERSON].unique()
    cbc = cbc.loc[~cbc[PERSON].isin(undated)]
    return visits(cbc, CBC_FIELD, CBC_LOW, CBC_HIGH), int(len(undated))


def guard_cbc_visit(rows, path, qt):
    events = qt.read_pheno(path, ["research_stage_date"])
    events = events.loc[events["stage"].eq(V2)].copy()
    events["v2_visit_day"] = local_day(qt.timestamp(events["research_stage_date"]))
    events = qt.stable_rows(events, ["v2_visit_day"])
    linked = rows.merge(events, on=PERSON, validate="one_to_one")
    earliest, latest = local_day(linked["first"]), local_day(linked["last"])
    # The clinic visit anchors the draw date. Processing can cross midnight.
    visit_close = linked["v2_visit_day"] + pd.Timedelta(days=1)
    return linked.loc[earliest.ge(linked["v2_visit_day"]) & latest.le(visit_close)]


def v2_labels(paths, warehouse, helper, qt):
    endpoint_map = {"qtc": ENDPOINTS["qtc"], "waist": body.ENDPOINTS["waist"]}
    for task, endpoint in endpoint_map.items():
        path = paths[endpoint.family] if endpoint.family != "anthropometrics" else paths["bmi"]
        qt.pheno_collection_column(path, REQUIRED_TIME)
        table, time_field, qc = visit_table(path, endpoint, qt)
        if time_field != REQUIRED_TIME:
            raise ValueError("Required V2 collection timestamp field is absent.")
        rows = table.loc[table["stage"].eq(V2)]
        yield task, rows, endpoint.fields[0], time_field, endpoint.low, endpoint.high, endpoint.unit, qc

    rows, undated = cbc_v2(warehouse, helper, qt)
    bound = guard_cbc_visit(rows, paths["events"], qt)
    yield "hemoglobin", bound, CBC_FIELD, CBC_TIME, CBC_LOW, CBC_HIGH, CBC_UNIT, {
        "v2_people_rejected_for_eligible_undated_cbc": undated,
        "v2_people_rejected_for_cbc_visit_date_alignment": len(rows) - len(bound),
    }


def endpoint_cohort(window, targets):
    time_fields = ["first", "last"]
    if "v2_visit_day" in targets:
        time_fields.append("v2_visit_day")
    linked = window.merge(
        targets[[PERSON, "value", *time_fields]].rename(columns={"value": "target"}),
        on=PERSON, validate="one_to_one",
    )
    earliest = local_day(linked["first"])
    latest = local_day(linked["last"])
    # Day precision across all endpoints. A retained mean uses only later readings.
    after_cutoff = earliest.gt(linked["last_input_day"])
    if "v2_visit_day" in linked:
        after_cutoff &= linked["v2_visit_day"].gt(linked["last_input_day"] + pd.Timedelta(days=1))
    after_v1 = earliest.gt(linked["anchor"] + pd.Timedelta(days=30))
    chronology = earliest.le(latest)
    cohort = linked.loc[after_cutoff & after_v1 & chronology].sort_values(PERSON).copy()
    counts = {
        "people_with_dated_v2_target": len(targets),
        "people_linked_before_chronology_check": len(linked),
        "people_with_all_v2_readings_after_cutoff_and_v1": len(cohort),
    }
    if len(cohort) >= MINIMUM:
        reference = cohort["v2_visit_day"] if "v2_visit_day" in cohort else local_day(cohort["first"])
        horizon = (reference - cohort["last_input_day"]).dt.days
        counts["cutoff_to_v2_days"] = {
            name: int(round(value))
            for name, value in zip(("q25", "median", "q75"), horizon.quantile([0.25, 0.5, 0.75]))
        }
        counts["cutoff_to_v2_reference"] = (
            "protocol-bound CBC visit date" if "v2_visit_day" in cohort else "earliest eligible V2 collection date"
        )
    return cohort, counts


def feature_contract(window):
    from hpp.glucose_windows import prespecified_inputs

    original_arms, comparisons = prespecified_inputs(window)
    arm_keys = ("recent_summary", "both_separate_summaries", "recent_daily", "both_daily")
    arms = {key: BASE + original_arms[key] for key in arm_keys}
    contrasts = {key: comparisons[key] for key in ("older_added_to_summary", "older_added_to_daily", PRIMARY)}
    contrasts.update({
        "ordered_over_summary_recent": {"recent_daily": 1, "recent_summary": -1},
        "ordered_over_summary_both": {"both_daily": 1, "both_separate_summaries": -1},
    })
    for weights in contrasts.values():
        if len(weights) < 2 or not set(weights).issubset(arms) or sum(weights.values()) != 0:
            raise ValueError("Invalid paired contrast weights.")
    return arms, contrasts


def cohort_eligibility(cohort, arms):
    features = sorted({field for panel in arms.values() for field in panel}.difference({"sex"}))
    if not np.isfinite(cohort[features + ["target"]].to_numpy(dtype=float)).all() or cohort["sex"].isna().any():
        raise ValueError("An eligible cohort contains missing or nonfinite inputs.")
    if cohort[PERSON].duplicated().any():
        raise ValueError("Cohort has duplicate participant identifiers.")
    split = cohort[PERSON].map(lambda person: split_assignment(person, NAMESPACE))
    parts = {role: cohort.loc[split.eq(role)] for role in REGIONS}
    counts = {role: len(part) for role, part in parts.items()}
    if min(counts.values()) < MINIMUM:
        return parts, counts, "insufficient_people_per_split"
    if any(part["target"].nunique() < 2 for part in parts.values()):
        return parts, counts, "insufficient_target_variation"
    return parts, counts, None


def score_task(parts, arms, contrasts):
    train, val, test = (parts[role] for role in REGIONS)
    forecasts, selected = {}, {}
    with threadpool_limits(limits=1):
        for key, panel in arms.items():
            forecasts[key], selected[key] = fit_arm(
                train, val, test, panel, ["sex"], "regression", "linear", "r2", SEED,
            )
        scores, effects, valid = assess(
            test["target"].to_numpy(), forecasts, contrasts, "r2", DRAWS, SEED + 100, MARGIN,
        )
    if valid < int(DRAWS * 0.99):
        raise ValueError("Paired bootstrap did not retain enough valid draws.")
    for effect in effects.values():
        lower, upper = effect["ci99_pointwise"]
        effect["signed_99"] = "positive" if lower > 0 else "negative" if upper < 0 else "unresolved"
        if lower > MARGIN:
            effect["practical_99"] = "positive"
        elif upper < -MARGIN:
            effect["practical_99"] = "negative"
        else:
            effect["practical_99"] = "equivalent" if effect["within_equivalence_margin"] else "unresolved"
    return {
        "status": "scored",
        "scores": scores,
        "paired_contrasts": effects,
        "selected_models": selected,
        "valid_draws": valid,
    }


def run(root, pilot, warehouse, helper, lock=None):
    qt, gly, tir = legacy_modules(pilot)
    gly.PHENO = root
    paths = {name: root / PHENO[name] for name in ("events", "bmi", "cgm_daily", "sessions", "ecg")}
    paths.update({"cbc": warehouse / "cbc.csv", "stage_helper": helper})
    code_paths = (
        Path(__file__), Path(score_matrix.__file__), WORK / "scalar.py",
        Path(body.__file__), WORK / "cbc.py", WORK / "glucose_windows.py",
        Path(qt.__file__), Path(gly.__file__), Path(tir.__file__),
        pilot / "warehouse.py",
    )
    source_snapshots = {name: qt.source_fingerprint(path) for name, path in paths.items()}
    code = {path.name: qt.source_fingerprint(path)[0]["sha256"] for path in code_paths}
    sources = {name: info[0] for name, info in source_snapshots.items()}
    if lock is not None and (lock.get("code") != code or lock.get("sources") != sources):
        raise ValueError("Sources or code changed since preflight.")

    windows = input_window(gly, qt, v1_events(paths["events"], qt), tir.FIELDS)
    window = join_pre_cutoff_bmi(windows, paths["bmi"], qt)
    arms, contrasts = feature_contract(window)
    prepared, tasks = {}, []
    for task, rows, field, time, low, high, unit, qc in v2_labels(paths, warehouse, helper, qt):
        cohort, counts = endpoint_cohort(window, rows)
        prepared[task], split_counts, problem = cohort_eligibility(cohort, arms)
        source, release = {
            "qtc": (f"{PHENO['ecg']}:{field}", "live Weizmann Pheno/10k"),
            "waist": (f"{PHENO['bmi']}:{field}", "live Weizmann Pheno/10k"),
            "hemoglobin": (f"10K/warehouse/cbc.csv:{field}", "live Weizmann 10K warehouse"),
        }[task]
        tasks.append({
            "task_id": task,
            "variant_id": VARIANT,
            "relation_to_original": "variant",
            "target_definition": f"Participant-stage V2 mean of {field}, valid {low} to {high} {unit}",
            "source_route": source,
            "source_release": release,
            "prediction_horizon": "End of V1 CGM day 6 to V2 visit",
            "feature_time_policy": "Baseline fields and six CGM day summaries dated by the fixed cutoff; all V2 source readings later.",
            "source_field": field,
            "source_time_column": time,
            "primary_metric": "r2",
            "panel_columns": arms,
            "split_namespace": NAMESPACE,
            "cohort_counts": {role: {"common": count} for role, count in split_counts.items()},
            "split_counts": split_counts,
            "cohort_qc": {**counts, **qc},
            "status": "preflight_ready" if problem is None else "insufficient_support",
            **({"reason": problem} if problem is not None else {}),
        })

    if tuple(result["task_id"] for result in tasks) != TASKS:
        raise ValueError("Target list changed.")
    eligibility = {
        "v1_people_with_prespecified_six_summary_window": len(windows),
        "v1_people_with_pre_cutoff_baseline_and_window": len(window),
    }
    result = {
        "aggregate_only": True,
        "scope": "Four matched CGM duration and representation conditions for three HPP V2 targets.",
        "variant_id": VARIANT,
        "sources": sources,
        "code": code,
        "split_namespace": NAMESPACE,
        "split_scope": "Previously used project discovery partition with endpoint-specific eligibility; people can overlap across outcomes.",
        "input_scope": (
            "One V1 CGM connection: earliest 6 consecutive valid calendar-day summaries "
            "starting within ±45 days of the V1 event, skipping the date of connection start. "
            "Days 5–6 are retained identically within representation when earlier days 1–4 are added. "
            "No subsequent CGM coverage or complete intraday sensor wear is required."
        ),
        "time_policy": (
            "Local Asia/Jerusalem calendar days. V1 age, sex and nearest unambiguous BMI "
            "within 30 days of V1, observed through the end of day 6. V2 visit mean uses dated "
            "readings on later days, with first reading more than 30 days after the V1 visit date. "
            "For CBC a unique V2 testing-center visit must follow at least one full intervening day. "
            "All assays are dated on the visit date or the following local day. The visit "
            "anchors the blood draw, with tested_at available only as an assay proxy."
        ),
        "source_documentation": {
            "cgm_daily": "https://knowledgebase.pheno.ai/datasets/017-cgm.html",
            "cbc_protocol": "https://phenoai.github.io/pheno-docs-expanded/datasets/019-cbc.html",
        },
        "primary_contrast": PRIMARY,
        "contrast_weights": contrasts,
        "equivalence_margin": MARGIN,
        "model_seed": SEED,
        "bootstrap_seed": SEED + 100,
        "minimum_n": {role: MINIMUM for role in REGIONS},
        "requested_draws": DRAWS,
        "bootstrap_unit": "Paired test participants; fitted Ridge and validation choices fixed.",
        "multiplicity": "Pointwise intervals; exploratory cross-endpoint evidence.",
        "sklearn_version": sklearn_version,
        "mode": "eligibility" if lock is None else "evaluation",
        "eligibility": eligibility,
        "tasks": tasks,
    }
    if lock is not None:
        if (lock.get("mode") != "eligibility" or lock.get("variant_id") != VARIANT
                or lock.get("contrast_weights") != contrasts or lock.get("tasks") != tasks
                or lock.get("eligibility") != result["eligibility"]
                or lock.get("sklearn_version") != result["sklearn_version"]):
            raise ValueError("Preflight receipt does not match the recomputed eligibility.")
        result["tasks"] = [
            {**item, **score_task(prepared[item["task_id"]], arms, contrasts)}
            if item["status"] == "preflight_ready" else item
            for item in tasks
        ]
    for name, path in paths.items():
        state = path.stat()
        snapshot = (state.st_size, state.st_mtime_ns, state.st_dev, state.st_ino)
        if snapshot != source_snapshots[name][1]:
            raise ValueError("An input changed during this execution.")
    result["status_counts"] = dict(Counter(item["status"] for item in result["tasks"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--warehouse", required=True, type=Path)
    parser.add_argument("--stage-helper", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Check sources and coverage without model fits (default).")
    mode.add_argument("--score", action="store_true")
    parser.add_argument("--confirm-from", type=Path, help="Aggregate preflight receipt from the same frozen bundle.")
    args = parser.parse_args()
    if not os.environ.get("JOB_ID"):
        parser.error("Use a laboratory SGE compute job.")
    if args.score != (args.confirm_from is not None):
        parser.error("Scoring requires exactly one aggregate preflight receipt.")
    if args.output.exists():
        parser.error("Refusing to overwrite a prior result.")
    try:
        lock_bytes = args.confirm_from.read_bytes() if args.score else None
        lock = json.loads(lock_bytes) if lock_bytes is not None else None
        if args.score and not isinstance(lock, dict):
            raise ValueError("Invalid preflight receipt.")
        result = run(args.pheno_root, args.pilot_dir, args.warehouse, args.stage_helper, lock)
        if lock_bytes is not None:
            result["preflight_receipt_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as error:
        parser.error(f"Laboratory Q×R source or evaluation contract failed ({type(error).__name__}).")


if __name__ == "__main__":
    main()
