"""Dated Weizmann-only adapters for function, bone density, age and questionnaire status."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from run_chemistry_body_matrix import variants_for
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

CURRENT = {
    "events": "population/10k/events.parquet",
    "bmi": "anthropometrics/10k/anthropometrics.parquet",
    "sleep": "sleep/10k/main.parquet",
}
FROZEN = {
    "events": "v1.2/events/events.parquet",
    "bmi": "v1.2/anthropometrics/anthropometrics.parquet",
    "sleep": "v1.2/sleep/sleep.parquet",
}
GRIP = "hand_grip/10k/hand_grip.parquet"
BONE = "bone_density/10k/bone_density.parquet"
BONE_FROZEN = "v1.2/bone_density/bone_density.parquet"
QUESTIONNAIRE = "psychological_and_social_health/10k/psychological_and_social_health.parquet"
QUESTIONNAIRE_FROZEN = "v1.2/psychological_and_social_health/psychological_and_social_health.parquet"
QUESTIONNAIRE_DICTIONARY = ("v1.2/psychological_and_social_health/metadata/"
                           "psychological_and_social_health_data_dictionary.csv")
QUESTIONNAIRE_CODING = "v1.2/metadata/coding_mapping.csv"
MIGRAINE = "v1.2/curated_phenotypes/dfs/migraine.parquet"
MIGRAINE_FIELD = "migraine__curated_phenotype"
MIGRAINE_LABELS = {
    "No reported migrane": 0,
    "Self reported migraine, untreated": 1,
    "Migraine with antimigraine preparations": 1,
    "Severe migraine with chronic treatment": 1,
}
LONELINESS_FIELD = "health_mental_current_lonely"
LONELINESS_LABELS = {"No": 0, "Yes": 1, "Do not know": 2}
LONELINESS_EXCLUDED = {"Prefer not to answer"}
LONELINESS_FROZEN_CODE = "100349"
LONELINESS_FROZEN_LABELS = {0: "No", 1: "Yes", -1: "Do not know", -3: "Prefer not to answer"}
LONELINESS_FROZEN_RELEASE = "Weizmann Pheno v1.2 questionnaire"
LONELINESS_EXACT = "frozen_v1_2_card_loneliness"
AGE_EXACT = "frozen_v1_2_card_chronological_age"
AGE_FIELD = "age_at_research_stage"
AGE_DICTIONARY = "v1.2/events/metadata/events_data_dictionary.csv"
AGE_LOADER_SOURCE = "pheno-utils 0.4.0, pheno_utils/pheno_loader.py:568–648"
AGE_LOADER_SHA256 = "be7a9c606cf7ded56611aed44dfee2f078a1c6794452016ff2e9acd658c8fb39"
SLEEP = (
    "ahi", "heart_rate_mean_during_sleep", "odi", "percent_of_deep_sleep_time",
    "percent_of_rem_sleep_time", "rdi", "saturation_mean", "saturation_min_value",
    "sleep_efficiency", "total_sleep_time",
)
BMD_FIELDS = {
    "femoral_neck_bmd": "femur_neck_mean_bmd",
    "lumbar_spine_bmd": "spine_l1_l4_bmd",
}
ENDPOINTS = {
    "maximum_bilateral_grip_strength": ("grip_piera_first", "grip_recorded_first_pair"),
    "femoral_neck_bmd": ("bone_single_dated_appointment",),
    "lumbar_spine_bmd": ("bone_dated_visit_mean",),
    "chronological_age": ("stage_event_age",),
    "migraine_status": ("frozen_v1_2_migraine",),
    "loneliness_status": ("baseline_loneliness",),
}
SOURCE_ERRORS = (OSError, KeyError, TypeError, ValueError, ImportError)


def watched(path, qt, fingerprints, snapshots):
    if path not in snapshots:
        fingerprints[str(path)], snapshots[path] = qt.source_fingerprint(path)
    return path


def pick_route(root, routes):
    for relative, release in routes:
        path = root / relative
        if path.is_file():
            return path, release
    raise FileNotFoundError("No declared source in a supported release.")


def read_measurements(path, fields, qt):
    time_field = qt.pheno_collection_column(path, None)
    frame = qt.read_pheno(path, list(fields) + [time_field])
    frame = frame.loc[frame["stage"].isin([V1, V2])].copy()
    frame["observed"] = qt.timestamp(frame[time_field])
    return frame, time_field


def aggregate_visits(frame, *, selector, low, high):
    keys = [PERSON, "stage"]
    valid = frame.loc[frame["value"].notna(), keys + ["observed", "value"]].drop_duplicates()
    undecidable = valid.loc[valid["observed"].isna(), keys].drop_duplicates()
    available = valid.loc[valid["observed"].notna()]
    if selector == "first":
        first = available.groupby(keys)["observed"].transform("min")
        available = available.loc[available["observed"].eq(first)]
        available = available.loc[~available.duplicated(keys, keep=False)]
    elif selector == "single_appointment":
        available = available.loc[~available.duplicated(keys, keep=False)]
    elif selector != "mean":
        raise ValueError("Unsupported source collapse.")
    visits = available.groupby(keys, as_index=False).agg(
        value=("value", "mean"), first=("observed", "min"), last=("observed", "max"),
    )
    allowed = visits["value"].between(low, high)
    bad = undecidable.assign(undated=True)
    visits = visits.loc[allowed].merge(bad, on=keys, how="left", validate="one_to_one")
    visits = visits.loc[visits["undated"].isna()].drop(columns="undated")
    return visits, {
        "eligible_undated_stage_groups_excluded": len(undecidable),
        "dated_targets_by_visit": {stage: int(visits["stage"].eq(stage).sum()) for stage in (V1, V2)},
    }


def grip_visits(path, endpoint, qt):
    sides = ["hand_grip_strength_left", "hand_grip_strength_right"]
    status = "piera_hand_grip_status"
    use_piera = endpoint == "grip_piera_first"
    grip, time_field = read_measurements(path, sides + ([status] if use_piera else []), qt)
    if use_piera:
        state = grip[status].astype("string")
        by_appointment = [grip[PERSON], grip["stage"], grip["observed"]]
        conflict = state.fillna("").groupby(by_appointment, dropna=False).transform("nunique").gt(1)
        grip = grip.loc[~conflict & state.eq("success").fillna(False)].copy()
    strengths = grip[sides].apply(pd.to_numeric, errors="coerce")
    both = strengths.ge(1).all(axis=1) & strengths.le(90).all(axis=1)
    grip["value"] = strengths.max(axis=1).where(both)
    visits, counts = aggregate_visits(grip, selector="first", low=1, high=90)
    return visits, counts, time_field


def bone_visits(path, task, qt):
    field = BMD_FIELDS[task]
    frame, time_field = read_measurements(path, [field], qt)
    recorded = pd.to_numeric(frame[field], errors="coerce")
    frame["value"] = recorded.where(np.isfinite(recorded))
    selector = "mean"
    if task == "femoral_neck_bmd":
        frame["value"] = frame["value"].where(frame["value"].between(0.01, 3))
        # A unique record provides one dated appointment without guessing how
        # multiple arrays would have been combined by the official loader.
        selector = "single_appointment"
    visits, counts = aggregate_visits(frame, selector=selector, low=0.01, high=3)
    return visits, counts, time_field


def visit_scores(task, variant, path, release, demo, bmi_time, qt, preflight, draws):
    if task == "maximum_bilateral_grip_strength":
        visits, qc, time_field = grip_visits(path, variant, qt)
        description = "Maximum of recorded first left/right strengths, both 1–90 kg."
        if variant == "grip_piera_first":
            description += " Literal Piera success required."
        else:
            description += " Piera status is not used in this declared recorded-pair variant."
    else:
        visits, qc, time_field = bone_visits(path, task, qt)
        description = f"{BMD_FIELDS[task]}, 0.01–3 g/cm². "
        description += ("Unique dated record per stage." if task == "femoral_neck_bmd"
                        else "Participant-stage mean before range filtering.")
    same, later = variants_for(visits, demo, list(BASE), time_field, bmi_time, qt)
    names = (("v1", same, "V1 contemporaneous recovery"),
             ("v1_to_v2", later, "V1 to V2"))
    records = []
    for suffix, frame, horizon in names:
        history = suffix == "v1_to_v2"
        spec = spec_for(
            task, f"{variant}_{suffix}", description, str(path), horizon,
            relation="variant", history=history,
            time_policy=("Unique V1 event and anchor window ±30 days. Latest V1 measurement "
                         "strictly before earliest V2 target." if history
                         else "Same-visit V1 recovery within ±30 days of a unique visit anchor."),
        )
        spec["source_release"] = release
        records.append(assessed(frame, spec, preflight, draws, cohort_qc=qc))
    return records


def age_targets(path, qt):
    age = qt.read_pheno(path, ["research_stage_date", "age_at_research_stage"])
    age = age.loc[age["stage"].eq(V1)].copy()
    age["target"] = pd.to_numeric(age["age_at_research_stage"], errors="coerce")
    age["target"] = age["target"].where(age["target"].between(18, 120))
    age["target_time"] = qt.timestamp(age["research_stage_date"])
    return qt.stable_rows(age, ["target", "target_time"])


def anthropometrics_age_targets(events, anthropometrics, dictionary, qt):
    with dictionary.open(encoding="utf-8-sig", newline="") as stream:
        fields = [row for row in csv.DictReader(stream) if row["tabular_field_name"] == AGE_FIELD]
    if len(fields) != 1 or (
        fields[0]["relative_location"] != FROZEN["events"].removeprefix("v1.2/")
        or fields[0]["field_string"].strip().casefold() != "age at research stage"
    ):
        raise ValueError("The frozen events dictionary does not bind the documented visit-age field.")

    rows = qt.read_pheno(events, ["research_stage_date", AGE_FIELD, "sex"])
    event = rows.loc[rows["stage"].eq(V1)].copy()
    event["target"] = pd.to_numeric(event[AGE_FIELD], errors="coerce").where(lambda age: age.between(18, 120))
    event["anchor"] = qt.timestamp(event["research_stage_date"])
    event["sex"] = event["sex"].astype("string").str.strip().replace("", pd.NA)
    event = qt.stable_rows(event, ["target", "anchor", "sex"])

    clock = qt.pheno_collection_column(anthropometrics, None)
    rows = qt.read_pheno(anthropometrics, [clock, "bmi"])
    measures = rows.loc[rows["stage"].eq(V1)].copy()
    event = event.merge(measures[[PERSON]].drop_duplicates(), on=PERSON, validate="one_to_one")
    measures["bmi_time"] = qt.timestamp(measures[clock])
    measures["bmi"] = pd.to_numeric(measures["bmi"], errors="coerce").where(lambda bmi: bmi.between(10, 100))
    candidates = measures[[PERSON, "bmi", "bmi_time"]].dropna().merge(
        event[[PERSON, "anchor"]], on=PERSON, validate="many_to_one",
    )
    candidates["lag"] = (candidates["bmi_time"] - candidates["anchor"]).abs()
    candidates = candidates.loc[candidates["lag"].le(pd.Timedelta(days=30))]
    nearest = candidates["lag"].eq(candidates.groupby(PERSON)["lag"].transform("min"))
    bmi = qt.stable_rows(candidates.loc[nearest], ["bmi", "bmi_time"])
    return event.merge(bmi[[PERSON, "bmi"]], on=PERSON, how="left", validate="one_to_one")


def migraine_labels(path, qt):
    fields = [PERSON, "research_stage", MIGRAINE_FIELD]
    if "cohort" in pq.read_schema(path).names:
        labels = qt.read_pheno(path, [MIGRAINE_FIELD])
    else:
        # The previously exercised frozen file has no cohort selector. The
        # caller intersects canonical keys with current 10K visit anchors.
        labels = pq.read_table(path, columns=fields).to_pandas(ignore_metadata=True)
        labels = labels.rename(columns={"research_stage": "stage"})
        original = labels[PERSON].astype("string").str.strip()
        normalized = original.str.lstrip("0")
        valid = original.str.fullmatch(r"[0-9]+", na=False) & normalized.fillna("").ne("")
        if not valid.loc[labels[MIGRAINE_FIELD].notna()].all():
            raise ValueError("Labeled source contains unsupported participant keys.")
        keys = pd.DataFrame({"original": original[valid], "normalized": normalized[valid]})
        if keys.drop_duplicates()["normalized"].duplicated().any():
            raise ValueError("Distinct label identifiers collapse under normalization.")
        labels = labels.loc[valid].assign(**{PERSON: normalized.loc[valid]})
    return labels


def v1_categorical(frame, field, labels, excluded, qt):
    candidates = frame.loc[frame["stage"].eq(V1), [PERSON, field]].dropna(subset=[field])
    candidates = candidates.loc[~candidates[field].isin(excluded)]
    if not candidates[field].isin(labels).all():
        raise ValueError("Undocumented category to target mapping.")
    candidates = qt.stable_rows(candidates, [field])
    return candidates.assign(target=candidates[field].map(labels))[[PERSON, "target"]]


def frozen_loneliness_labels(root, watched_source):
    with watched_source(root / QUESTIONNAIRE_DICTIONARY).open(encoding="utf-8-sig", newline="") as stream:
        field_rows = [row for row in csv.DictReader(stream)
                      if row["tabular_field_name"] == LONELINESS_FIELD]
    if (len(field_rows) != 1 or field_rows[0]["data_coding"] != LONELINESS_FROZEN_CODE
            or field_rows[0]["relative_location"] != QUESTIONNAIRE_FROZEN.removeprefix("v1.2/")):
        raise ValueError("Field and coding do not match the frozen questionnaire dictionary.")
    with watched_source(root / QUESTIONNAIRE_CODING).open(encoding="utf-8-sig", newline="") as stream:
        mappings = [(int(row["coding"]), row["english"]) for row in csv.DictReader(stream)
                    if row["code_number"] == LONELINESS_FROZEN_CODE]
    if len(mappings) != len(LONELINESS_FROZEN_LABELS) or dict(mappings) != LONELINESS_FROZEN_LABELS:
        raise ValueError("The frozen questionnaire codebook does not match the declared labels.")
    return dict(mappings)


def loneliness_targets(path, qt, watched_source, frozen):
    raw = qt.read_pheno(path, [LONELINESS_FIELD])
    if frozen:
        root = path.parents[2]
        mapping = frozen_loneliness_labels(root, watched_source)
        raw = raw.loc[raw["stage"].eq(V1)].copy()
        codes = raw[LONELINESS_FIELD]
        if not codes.dropna().isin(mapping).all():
            raise ValueError("Unmapped frozen questionnaire response.")
        raw[LONELINESS_FIELD] = codes.map(mapping)
    return v1_categorical(raw, LONELINESS_FIELD, LONELINESS_LABELS, LONELINESS_EXCLUDED, qt)


def baseline_sleep(path, demo, qt):
    raw, _ = read_measurements(path, SLEEP, qt)
    raw = raw.loc[raw["stage"].eq(V1)].merge(
        demo[[PERSON, "anchor"]], on=PERSON, how="inner", validate="many_to_one",
    )
    raw = raw.loc[(raw["observed"] - raw["anchor"]).abs().le(pd.Timedelta(days=30))].copy()
    raw[list(SLEEP)] = raw[list(SLEEP)].apply(pd.to_numeric, errors="coerce")
    raw[list(SLEEP)] = raw[list(SLEEP)].where(np.isfinite(raw[list(SLEEP)]))
    return raw[[PERSON, "observed"] + list(SLEEP)].drop_duplicates().groupby(PERSON, as_index=False)[list(SLEEP)].mean()


def classify_or_age(task, variant, path, release, demo, events, sleep_path, qt, watched_source, preflight, draws,
                    *, exact_age_inputs=None):
    exact_loneliness = task == "loneliness_status" and variant == LONELINESS_EXACT
    exact_age = task == "chronological_age" and variant == AGE_EXACT
    if exact_age:
        anthropometrics, dictionary = exact_age_inputs
        target = anthropometrics_age_targets(events, anthropometrics, dictionary, qt)
        description = "V1 chronological age in years (18–120) on anthropometric rows joined to unambiguous event age."
        base, kind = ["sex", "bmi"], "regression"
    elif task == "chronological_age":
        target = age_targets(events, qt)
        description = "Age at the V1 research-stage event in years; sex and BMI only as baseline inputs."
        base, kind = ["sex", "bmi"], "regression"
    elif task == "migraine_status":
        target = v1_categorical(migraine_labels(path, qt), MIGRAINE_FIELD, MIGRAINE_LABELS, set(), qt)
        description = "Frozen v1.2 curated migraine with three positive states and explicit no-reported-migraine control."
        base, kind = list(BASE), "binary"
    else:
        frozen = release == LONELINESS_FROZEN_RELEASE
        if exact_loneliness:
            expected = Path(QUESTIONNAIRE_FROZEN).parts
            if not frozen or path.parts[-len(expected):] != expected:
                raise ValueError("The card-defined loneliness route requires the documented frozen questionnaire file.")
        target = loneliness_targets(path, qt, watched_source, frozen)
        description = "V1 self-report No, Yes and Do not know; nonresponse and prefer-not-to-answer excluded."
        if frozen:
            description += " Frozen questionnaire dictionary and codebook 100349 verified."
        base, kind = list(BASE), "multiclass"
    if not exact_age:
        target = target.merge(demo, on=PERSON, how="left", validate="one_to_one")
    if task == "migraine_status":
        target = target.loc[target["anchor"].notna()]
    if task == "chronological_age" and not exact_age:
        same_appointment = target["target_time"].eq(target["anchor"])
        target.loc[~same_appointment, base] = np.nan
    results = []
    for suffix, added in (("baseline", ()), ("sleep", SLEEP)):
        variant_id = f"{variant}_{suffix}"
        try:
            frame = target
            if added:
                sleep = baseline_sleep(watched_source(sleep_path), target if exact_age else demo, qt)
                frame = frame.merge(sleep, on=PERSON, how="left", validate="one_to_one")
            source = str(path) if not exact_age else f"{anthropometrics} joined to {events}:{AGE_FIELD}"
            spec = spec_for(
                task, variant_id, description, source, "V1 contemporaneous recovery",
                relation="original_definition" if exact_loneliness or exact_age else "variant", base=base, added=added,
                time_policy="V1 anchor only. Objective sleep uses dated records within ±30 days of that anchor.",
            )
            spec["source_release"] = release
            spec["kind"] = kind
            if kind == "multiclass":
                spec["metric"] = "balanced_accuracy"
            if exact_loneliness:
                spec["source_snapshot"] = (
                    "The frozen v1.2 literal questionnaire field and dictionary 100349 implement the card label. "
                    "The card does not pin an export release; author evaluator export parity is unverified."
                )
                spec["prior_exposure"] = (
                    "Previously evaluated HPP project discovery split; does not reproduce the author split."
                )
            if exact_age:
                spec["source_snapshot"] = (
                    f"Direct event-join subset of {AGE_LOADER_SOURCE} (source archive SHA-256: {AGE_LOADER_SHA256}). "
                    "Birth-date fallback and private author evaluator parity are unverified."
                )
                spec["prior_exposure"] = "Project discovery split with prior age evaluations; author split unverified."
            results.append(assessed(frame, spec, preflight, draws, eligible_v1_targets=int(len(target))))
        except SOURCE_ERRORS as error:
            results.append(safe_failure(task, variant_id, error))
    return results


def run(root, pilot, selected, *, preflight, draws, loneliness_exact_source=False, chronological_age_exact_source=False):
    qt, _, _ = legacy_modules(pilot)
    fingerprints, snapshots, cached_demos, results = {}, {}, {}, []

    def watched_source(path):
        return watched(path, qt, fingerprints, snapshots)

    for task, variants in ENDPOINTS.items():
        if selected and task not in selected:
            continue
        if task == "loneliness_status" and loneliness_exact_source:
            variants = (LONELINESS_EXACT,)
        if task == "chronological_age" and chronological_age_exact_source:
            variants = (AGE_EXACT,)
        for variant in variants:
            temporal = task in BMD_FIELDS or task == "maximum_bilateral_grip_strength"
            try:
                if task == "maximum_bilateral_grip_strength":
                    path, release = root / GRIP, "Weizmann Pheno/10k grip"
                    bindings = CURRENT
                elif task in BMD_FIELDS:
                    path, release = pick_route(root, (
                        (BONE, "Weizmann Pheno/10k bone density"),
                        (BONE_FROZEN, "Weizmann Pheno v1.2 bone density"),
                    ))
                    bindings = FROZEN if "v1.2" in release else CURRENT
                elif task == "loneliness_status":
                    if variant == LONELINESS_EXACT:
                        path, release = root / QUESTIONNAIRE_FROZEN, LONELINESS_FROZEN_RELEASE
                    else:
                        path, release = pick_route(root, (
                            (QUESTIONNAIRE, "Weizmann Pheno/10k questionnaire candidate"),
                            (QUESTIONNAIRE_FROZEN, LONELINESS_FROZEN_RELEASE),
                        ))
                    bindings = FROZEN if release == LONELINESS_FROZEN_RELEASE else CURRENT
                elif task == "migraine_status":
                    path = root / MIGRAINE
                    release = "Weizmann frozen v1.2 labels, current 10K demographics"
                    bindings = CURRENT
                elif variant == AGE_EXACT:
                    path = root / FROZEN["bmi"]
                    release = "Weizmann Pheno v1.2 anthropometrics and events"
                    bindings = FROZEN
                else:
                    path = root / CURRENT["events"]
                    release = "Weizmann Pheno/10k research-stage event age"
                    bindings = CURRENT
                watched_source(path)
                paths = {name: root / relative for name, relative in bindings.items()}
                group = (watched_source(paths["events"]), watched_source(paths["bmi"]))
                if variant == AGE_EXACT:
                    age_inputs = (paths["bmi"], watched_source(root / AGE_DICTIONARY))
                    results.extend(classify_or_age(task, variant, path, release, None, paths["events"],
                                                   paths["sleep"], qt, watched_source, preflight, draws,
                                                   exact_age_inputs=age_inputs))
                    continue
                if group not in cached_demos:
                    cached_demos[group] = v1_demographics(paths, qt)
                demo, bmi_time = cached_demos[group]
                if temporal:
                    results.extend(visit_scores(task, variant, path, release, demo, bmi_time, qt, preflight, draws))
                else:
                    results.extend(classify_or_age(task, variant, path, release, demo, paths["events"],
                                                   paths["sleep"], qt, watched_source, preflight, draws))
            except SOURCE_ERRORS as error:
                suffixes = ("v1", "v1_to_v2") if temporal else ("baseline", "sleep")
                results.extend(safe_failure(task, f"{variant}_{suffix}", error) for suffix in suffixes)

    for path, before in snapshots.items():
        observed = path.stat()
        if before != (observed.st_size, observed.st_mtime_ns, observed.st_dev, observed.st_ino):
            raise ValueError("A fingerprinted source changed during this run.")
    return {
        "mode": "eligibility" if preflight else "evaluation",
        "scope": "Weizmann HPP functional, age and categorical discovery evaluations",
        "split_namespace": NAMESPACE,
        "aggregate_only": True,
        "sources": fingerprints,
        "status_counts": dict(Counter(row["status"] for row in results)),
        "tasks": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--task", action="append", choices=sorted(ENDPOINTS))
    parser.add_argument("--loneliness-exact-source", action="store_true",
                        help="Use the card-defined loneliness label on the documented frozen questionnaire release.")
    parser.add_argument("--chronological-age-exact-source", action="store_true",
                        help="Use card-defined age on frozen V1 anthropometrics rows with an explicit event age.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", default=4000, type=int)
    args = parser.parse_args()
    try:
        result = run(args.pheno_root, args.pilot_dir, args.task, preflight=args.preflight, draws=args.draws,
                     loneliness_exact_source=args.loneliness_exact_source,
                     chronological_age_exact_source=args.chronological_age_exact_source)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except SOURCE_ERRORS:
        parser.error("Laboratory source or score contract failed. No person-level data emitted.")
