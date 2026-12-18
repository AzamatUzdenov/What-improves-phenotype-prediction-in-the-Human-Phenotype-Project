"""Build an aggregate-only observational analogue of PhenoBench C1 on Weizmann."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from run_next_night_eligibility import (
    DIET,
    KEYS,
    PERSON,
    ROOT,
    SLEEP,
    SLEEP_FIELDS,
    TZ,
    aggregate_count,
    aware_time,
    measures,
    read,
    sleep_hr_quality,
    source_digest,
    weighted_sleep_hr,
)

EVENTS = "population/10k/events.parquet"
BODY = "anthropometrics/10k/anthropometrics.parquet"
BODY_CLOCK = "collection_timestamp"
NUTRIENT_MAP = "v1.2/diet_logging/sr_legacy_mapping.csv"
NUTRIENTS = ("calories_kcal", "dietary_fiber_g", "alcohol_g")
ADJUSTMENT = (
    "age", "sex", "bmi", "s0_total_sleep_minutes", "s0_sleep_efficiency_pct",
    "s0_waso_minutes", "s0_rem_pct", "s0_sleep_hr_bpm", "d0_fiber_density",
    "d0_energy_kcal", "d0_alcohol_g", "d1_weekend",
)
TASK = "diet_sleep_causal_effect"
VARIANT = "posix_10k_observed_index_reduced_adjustment"
VERSION = "local-days-sequence-v1"
DAY = pd.Timedelta(days=1)


def hash_id(key, value):
    return int.from_bytes(hashlib.sha256(f"{VARIANT}:{key}:{value}".encode()).digest()[:8], "big")


def local_day(clock):
    return clock.dt.tz_localize(None).dt.normalize()


def mapped_nutrients(rows, path, *, full_panel=False):
    names = {"food_id": "food_id", "caffeine_mg": "map_caffeine", "energy_kcal": "map_energy",
             "alcohol__ethyl_g": "map_alcohol", "fiber__total_dietary_g": "map_fiber"}
    lookup = pd.read_csv(path, usecols=list(names)).rename(columns=names)
    for field in names.values():
        lookup[field] = pd.to_numeric(lookup[field], errors="coerce").astype(float)
        lookup[field] = lookup[field].where(np.isfinite(lookup[field]) & lookup[field].ge(0))
    lookup = lookup.loc[lookup["food_id"].mod(1).eq(0)].drop_duplicates()
    lookup = lookup.loc[~lookup["food_id"].duplicated(keep=False)]
    rows = rows.merge(lookup, on="food_id", validate="many_to_one", how="left")
    weight = pd.to_numeric(rows["weight_g"], errors="coerce").astype(float)
    weight = weight.where(np.isfinite(weight) & weight.gt(0))
    energy = rows["calories_kcal"].astype(float)
    energy_ok = (rows["map_energy"] * weight / 100 - energy).abs().le(np.maximum(1, .02 * energy))
    stats = {"events": aggregate_count(len(rows)), "energy_concordant_events": aggregate_count(int(energy_ok.sum()))}
    if full_panel:
        names = {
            "calories_kcal": "map_energy", "dietary_fiber_g": "map_fiber",
            "alcohol_g": "map_alcohol", "caffeine_mg": "map_caffeine",
        }
        for logged, mapped in names.items():
            rows[logged] = rows[mapped] * weight / 100
        stats["complete_four_nutrient_events"] = aggregate_count(int(rows[list(names)].notna().all(axis=1).sum()))
        return rows, stats
    for logged, mapped in (("dietary_fiber_g", "map_fiber"), ("alcohol_g", "map_alcohol")):
        original = rows[logged].astype(float)
        recovered = (rows[mapped] * weight / 100).where(energy_ok)
        overlap = original.notna() & recovered.notna()
        agrees = overlap & (original - recovered).abs().le(np.maximum(.05, .02 * original))
        n_overlap, n_agrees = int(overlap.sum()), int(agrees.sum())
        # Do not extend the source based on coverage alone. Require substantial
        # overlap with measured values before filling any absent entries.
        certified = n_overlap >= 500 and n_agrees / n_overlap >= .95
        filled = original.isna() & recovered.notna() & certified
        rows[logged] = original.where(~filled, recovered)
        stats[logged] = {
            "overlap": aggregate_count(n_overlap), "agrees": aggregate_count(n_agrees),
            "passed_overlap_rule": certified, "filled_events": aggregate_count(int(filled.sum())),
        }
    rows["caffeine_mg"] = (rows["map_caffeine"] * weight / 100).where(weight.notna())
    stats["caffeine_mapping_events"] = aggregate_count(int(rows["caffeine_mg"].notna().sum()))
    stats["caffeine_with_energy_concordance"] = aggregate_count(int((rows["caffeine_mg"].notna() & energy_ok).sum()))
    # Require independently corroborated mapping for an analysis dose.
    rows["caffeine_mg"] = rows["caffeine_mg"].where(energy_ok)
    return rows, stats


def diet_days(path, mapping=None, *, full_panel=False):
    extras = ["food_id", "weight_g"] if mapping else []
    rows = read(path, ["collection_timestamp", *NUTRIENTS, *extras], restrict_to_10k=True)
    mapping_audit = {}
    if mapping is not None:
        rows, mapping_audit = mapped_nutrients(rows, mapping, full_panel=full_panel)
    else:
        rows["caffeine_mg"] = np.nan
    rows["clock"] = aware_time(rows["collection_timestamp"])
    # An undated entry cannot be assigned to a meal day. Exclude its
    # participant-stage diet records instead of silently losing its contribution.
    undated = rows.loc[rows["clock"].isna(), KEYS].drop_duplicates()
    rows = rows.dropna(subset=["clock"])
    if not undated.empty:
        rows = rows.merge(undated.assign(undated=True), how="left", on=KEYS, validate="many_to_one")
        rows = rows.loc[rows["undated"].isna()].copy()
    rows["day"] = local_day(rows["clock"])
    energy = pd.to_numeric(rows["calories_kcal"], errors="coerce")
    known = np.isfinite(energy) & energy.ge(0)
    positive = known & energy.gt(0)
    rows["unknown_energy"] = ~known
    rows["positive"] = positive
    rows["positive_clock"] = rows["clock"].where(positive)
    rows["energy"] = energy.where(known)
    for field in NUTRIENTS[1:]:
        values = pd.to_numeric(rows[field], errors="coerce")
        # Do not declare missing nutrients on positive-energy records to be zero.
        rows[field] = values.where(np.isfinite(values) & values.ge(0))
        if not full_panel:
            rows[field] = rows[field].where(~known | positive, 0)
    nutrients_required = known if full_panel else positive
    rows["unknown_fiber"] = ~known | (nutrients_required & rows["dietary_fiber_g"].isna())
    rows["unknown_alcohol"] = ~known | (nutrients_required & rows["alcohol_g"].isna())
    rows["unknown_caffeine"] = rows["caffeine_mg"].isna()
    days = rows.groupby([*KEYS, "day"], as_index=False).agg(
        first_positive=("positive_clock", "min"), last_positive=("positive_clock", "max"),
        last_logged_event=("clock", "max"), energy=("energy", "sum"), fiber=("dietary_fiber_g", "sum"),
        alcohol=("alcohol_g", "sum"), unknown_fiber=("unknown_fiber", "any"),
        unknown_alcohol=("unknown_alcohol", "any"), caffeine=("caffeine_mg", "sum"),
        unknown_caffeine=("unknown_caffeine", "any"),
    )
    days["fiber_known"] = days["energy"].gt(0) & ~days["unknown_fiber"]
    days["density"] = (100 * days["fiber"] / days["energy"]).where(days["fiber_known"])
    days["alcohol"] = days["alcohol"].where(~days["unknown_alcohol"])
    days["caffeine"] = days["caffeine"].where(~days["unknown_caffeine"])
    return days, undated[PERSON].nunique(), mapping_audit


def sleep_sessions(path):
    fields = [*SLEEP_FIELDS, "night", "study_start_time", "study_end_time",
              "sleep_efficiency", "total_wake_time_after_sleep_onset"]
    rows = read(path, fields, restrict_to_10k=True).drop_duplicates()
    rows["start"] = aware_time(rows["study_start_time"])
    rows["end"] = aware_time(rows["study_end_time"])
    ordinal = pd.to_numeric(rows["night"], errors="coerce")
    rows["ordinal"] = ordinal.where(ordinal.between(0, 30) & ordinal.mod(1).eq(0)).astype("Int64")
    rows["hr"] = weighted_sleep_hr(rows, sleep_hr_quality(rows))
    rows["s0_sleep_efficiency_pct"] = rows["sleep_efficiency"].where(rows["sleep_efficiency"].between(0, 100))
    waso = rows["total_wake_time_after_sleep_onset"]
    rows["s0_waso_minutes"] = (waso.where(waso.ge(0) & waso.le((rows["end"]-rows["start"]).dt.total_seconds())) / 60)
    rows["s0_total_sleep_minutes"] = rows["total_sleep_time"] / 60
    rows["s0_rem_pct"] = 100 * rows["total_rem_sleep_time"] / rows["total_sleep_time"]
    # Preserve ambiguous records when selecting the preceding sleep, with no
    # valid adjustment values, so an earlier clean session is never substituted.
    bad = rows[KEYS + ["ordinal"]].duplicated(keep=False) | rows[KEYS + ["end"]].duplicated(keep=False)
    rows["ambiguous"] = bad | rows["ordinal"].isna()
    return rows


def merge_preceding(left, right, left_clock, right_clock, *, tolerance=None):
    return pd.merge_asof(
        left.sort_values(left_clock, kind="stable"), right.sort_values(right_clock, kind="stable"),
        left_on=left_clock, right_on=right_clock, by=KEYS,
        allow_exact_matches=False, direction="backward", tolerance=tolerance,
    )


def attach_demographics(rows, root):
    adults = read(root / EVENTS, ["research_stage_date", "age_at_research_stage", "sex"], restrict_to_10k=True)
    events_day = pd.to_datetime(adults["research_stage_date"], errors="coerce")
    if isinstance(events_day.dtype, pd.DatetimeTZDtype):
        events_day = local_day(aware_time(events_day))
    else:
        events_day = events_day.dt.normalize()
    adults = adults.assign(event_day=events_day, age=pd.to_numeric(adults["age_at_research_stage"], errors="coerce"))
    adults["sex"] = adults["sex"].astype("string").str.strip().replace("", pd.NA)
    adults = adults[KEYS + ["event_day", "age", "sex"]].drop_duplicates()
    adults = adults.loc[~adults.duplicated(KEYS, keep=False) & adults["age"].between(18, 120)]
    joined = rows.merge(adults, on=KEYS, how="inner", validate="many_to_one")
    # The event table supplies only date-level provenance. Same-day event
    # data cannot be proven to have been known at the first reported meal.
    joined = joined.loc[joined["event_day"].lt(joined["day"]) & joined["sex"].notna()].copy()
    # Match merge_asof clocks explicitly, including nanosecond precision.
    body = read(root / BODY, [BODY_CLOCK, "bmi"], restrict_to_10k=True)
    body["body_clock"] = aware_time(body[BODY_CLOCK]).astype(f"datetime64[ns, {TZ}]")
    body["bmi"] = pd.to_numeric(body["bmi"], errors="coerce").where(lambda bmi: bmi.between(10, 100))
    body = body[KEYS + ["body_clock", "bmi"]].drop_duplicates().dropna(subset=["body_clock"])
    conflicting = body.duplicated(KEYS + ["body_clock"], keep=False)
    body.loc[conflicting, "bmi"] = np.nan
    body = body.drop_duplicates(KEYS + ["body_clock"])
    return merge_preceding(joined, body, "time_zero", "body_clock").dropna(subset=["bmi"])


def baseline_eligible(days, sleep, root, *, full_panel=False):
    origins = days.loc[days["first_positive"].notna()].rename(
        columns={"first_positive": "time_zero", "energy": "d1_energy", "fiber_known": "d1_observed"},
    )
    origins["time_zero"] = origins["time_zero"].astype(f"datetime64[ns, {TZ}]")
    origins = origins.assign(d0_day=origins["day"] - DAY)
    d0 = days[KEYS + ["day", "density", "energy", "alcohol", "caffeine", "last_logged_event"]].rename(columns={
        "day": "d0_day", "density": "d0_fiber_density", "energy": "d0_energy_kcal",
        "alcohol": "d0_alcohol_g", "caffeine": "d0_caffeine_mg", "last_logged_event": "d0_last",
    })
    with_d0 = origins.merge(d0, on=KEYS + ["d0_day"], how="inner", validate="one_to_one")
    required = ["d0_fiber_density", "d0_alcohol_g", "d0_last"]
    if full_panel:
        required.append("d0_caffeine_mg")
    with_d0 = with_d0.dropna(subset=required)
    s0 = sleep[KEYS + ["start", "end", "ordinal", "hr", "ambiguous",
                      *ADJUSTMENT[3:7]]].dropna(subset=["end"]).rename(columns={
        "start": "s0_start", "end": "s0_end", "hr": "s0_sleep_hr_bpm",
    })
    s0["s0_end"] = s0["s0_end"].astype(f"datetime64[ns, {TZ}]")
    linked = merge_preceding(with_d0, s0, "time_zero", "s0_end", tolerance=DAY)
    proper = linked["d0_last"].lt(linked["s0_start"]) & linked["ambiguous"].eq(False)
    with_s0 = linked.loc[proper].dropna(subset=list(ADJUSTMENT[3:8])).copy()
    eligible = attach_demographics(with_s0, root)
    eligible["d1_weekend"] = eligible["day"].dt.dayofweek.ge(4) & eligible["day"].dt.dayofweek.le(5)
    eligible["fold"] = eligible[PERSON].map(lambda p: hash_id("out-of-fold-v1", p) % 5)
    return eligible, {
        "observed_first_positive_d1": measures(origins), "complete_preceding_d0": measures(with_d0),
        "valid_s0_before_index": measures(with_s0), "dated_preindex_adjustment": measures(eligible),
    }


def followup(eligible, sleep, cutoff):
    s1 = sleep.loc[~sleep["ambiguous"], KEYS + [
        "ordinal", "start", "end", "hr", "quality_score_heart_rate",
    ]].rename(columns={"start": "s1_start", "end": "s1_end", "hr": "outcome_bpm",
                       "quality_score_heart_rate": "quality"})
    rows = eligible.assign(ordinal=eligible["ordinal"] + 1).merge(
        s1, how="left", on=KEYS + ["ordinal"], validate="many_to_one",
    )
    in_window = rows["s1_start"].gt(rows["time_zero"]) & rows["s1_start"].le(rows["time_zero"] + 36*pd.Timedelta(hours=1))
    rows["s1_observed"] = in_window & rows["outcome_bpm"].notna() & rows["last_logged_event"].lt(rows["s1_start"])
    rows["treated"] = rows["density"].ge(cutoff).astype(int)
    return rows


def study(root, score_from=None, *, use_mapping=False, full_panel=False):
    paths = (DIET, SLEEP, EVENTS, BODY) + ((NUTRIENT_MAP,) if use_mapping else ())
    fingerprints = {name: source_digest(root / name) for name in paths}
    days, excluded, mapping_audit = diet_days(
        root / DIET, root / NUTRIENT_MAP if use_mapping else None, full_panel=full_panel,
    )
    sleep = sleep_sessions(root / SLEEP)
    eligible, counts = baseline_eligible(days, sleep, root, full_panel=full_panel)
    fields = list(ADJUSTMENT)
    if full_panel:
        fields.insert(fields.index("d0_alcohol_g"), "d0_caffeine_mg")
    cutoff_rows = eligible.loc[eligible[PERSON].map(lambda p: hash_id("baseline-cutoff-v1", p) % 10 < 3)]
    enough_cutoff = cutoff_rows[PERSON].nunique() >= 30
    threshold = float(cutoff_rows["d0_fiber_density"].median()) if enough_cutoff else None
    roster_counts = {"eligibility": counts, "d0_cutoff_roster": measures(cutoff_rows),
                     "diet_undated_people": aggregate_count(excluded)}
    snapshot = {
        "contract": VERSION + ("-full-sr-panel" if full_panel else "-same-release-nutrient-recovery" if use_mapping else ""),
        "source_sha256": fingerprints,
        "cutoff_g_per_100_kcal": threshold,
        "adjustment_fields": fields,
    }
    payload = {
        "task_id": TASK, "variant_id": VARIANT, "relation_to_original": "variant",
        "status": "aggregate_trial_preflight_only", "snapshot": snapshot, "counts": roster_counts,
        "population": "10K participant-stage-days with observed first positive D1 event and valid pre-index D0/S0",
        "limitations": [
            "No known fully unlogged D1 days or verified complete food intake.",
            "The fitted reduced adjustment omits D0 caffeine; no pinned author roster, threshold, or folds.",
            "Raw food event time does not prove the time it was entered into the diary.",
            "Agreement of adjustment methods does not establish absence of confounding.",
        ],
    }
    if use_mapping:
        payload["variant_id"] = VARIANT + "__same_release_nutrients"
        payload["nutrient_mapping_audit"] = mapping_audit
    if full_panel:
        payload["variant_id"] = "posix_10k_observed_index_full_sr_legacy_panel"
        payload["limitations"][1] = (
            "A single registered USDA SR Legacy mapping supplies all diet nutrients; "
            "this distinct nutrient reference does not bind the pinned author roster, dose, threshold, or folds."
        )
    if threshold is not None:
        rows = followup(eligible, sleep, threshold)
        complete = rows.loc[rows["d1_observed"] & rows["s1_observed"]].copy()
        roster_counts["d1_s1_observation"] = {
            f"d1_{a}_s1_{b}": measures(rows.loc[rows["d1_observed"].eq(a) & rows["s1_observed"].eq(b)])
            for a in (0, 1) for b in (0, 1)
        }
        roster_counts["complete"] = measures(complete)
        if use_mapping:
            caffeine_count = ("complete_with_mapped_d0_caffeine" if full_panel
                              else "complete_with_corroborated_d0_caffeine")
            roster_counts[caffeine_count] = measures(
                complete.loc[complete["d0_caffeine_mg"].notna()],
            )
        roster_counts["by_fold_and_treatment"] = {
            str(fold): {str(arm): measures(complete.loc[complete["fold"].eq(fold) & complete["treated"].eq(arm)])
                        for arm in (0, 1)}
            for fold in range(5)
        }
        snapshot["complete_roster_sha256"] = hashlib.sha256(
            pd.util.hash_pandas_object(
                complete.sort_values([PERSON, "time_zero"])[[PERSON, "time_zero", "fold", "treated"]],
                index=False,
            ).to_numpy().tobytes(),
        ).hexdigest()
        if score_from is not None:
            if score_from.get("snapshot") != snapshot or score_from.get("counts") != roster_counts:
                raise ValueError("The trial does not match the protected preflight.")
            from fit_diet_sleep_analogue import evaluate_complete
            result = evaluate_complete(complete, fields)
            result["limitations"] = payload["limitations"] + result["limitations"]
            payload.update(result)
    if fingerprints != {name: source_digest(root / name) for name in paths}:
        raise ValueError("A protected source changed during the trial build.")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-from", type=Path)
    mapping = parser.add_mutually_exclusive_group()
    mapping.add_argument("--use-mapping", action="store_true")
    mapping.add_argument("--full-sr-panel", action="store_true")
    args = parser.parse_args()
    try:
        preflight = json.loads(args.score_from.read_text()) if args.score_from else None
        payload = study(args.pheno_root, preflight, use_mapping=args.use_mapping or args.full_sr_panel,
                        full_panel=args.full_sr_panel)
        with args.output.open("x", encoding="utf-8") as out:
            out.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as error:
        frames = traceback.extract_tb(error.__traceback__)
        location = " > ".join(f"{frame.name}:{frame.lineno}" for frame in frames
                              if Path(frame.filename).name == Path(__file__).name)
        parser.error(f"Protected analogue failed ({type(error).__name__}, {location}). No records were emitted.")


if __name__ == "__main__":
    main()
