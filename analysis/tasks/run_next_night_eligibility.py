"""Build a timestamp-defined next-night variant in memory and emit eligibility counts."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(os.environ["HPP_ROOT"])
DIET = "v1.2/diet_logging/diet_logging_events.parquet"
SLEEP = "sleep/10k/main.parquet"
TZ = "Asia/Jerusalem"
NAMESPACE = "phenobench-next-night-posix-discovery-v1"
PERSON = "participant_id"
KEYS = [PERSON, "research_stage"]
MACROS = ["calories_kcal", "carbohydrate_g", "lipid_g", "protein_g"]
DIET_FIELDS = [
    "calories_kcal", "carbohydrate_g", "lipid_g", "protein_g", "sodium_mg",
    "dietary_fiber_g", "alcohol_g",
]
SLEEP_FIELDS = [
    "heart_rate_mean_during_nrem", "heart_rate_mean_during_rem",
    "total_sleep_time", "total_rem_sleep_time", "quality_score_heart_rate",
]
DIRECT_HR = "heart_rate_mean_during_sleep"
COLLECTION_FIELDS = ("collection_timestamp", "collection_date")
# Explicit study-stage spellings from LabData/DataLoaders/helpers_10k.py.
STAGES = {
    "baseline": "00_00_visit", "00_00_visit": "00_00_visit",
    "02visit": "02_00_visit", "02_visit": "02_00_visit", "02_00_visit": "02_00_visit",
}


def read(path, fields, *, restrict_to_10k=False):
    frame = pq.read_table(path, columns=KEYS + fields + (["cohort"] if restrict_to_10k else [])).to_pandas(
        ignore_metadata=True,
    )
    if restrict_to_10k:
        frame = frame.loc[frame["cohort"].astype("string").str.strip().str.casefold().eq("10k")].copy()
    frame["research_stage"] = frame["research_stage"].astype("string").str.strip().map(STAGES)
    return frame.loc[frame[PERSON].notna() & frame["research_stage"].notna()].copy()


def aware_time(values):
    if not isinstance(values.dtype, pd.DatetimeTZDtype):
        raise ValueError("Expected source timestamp with verified timezone metadata.")
    return values.dt.tz_convert(TZ)


def diet_days(path, *, restrict_to_10k=False):
    frame = read(path, ["collection_timestamp", *DIET_FIELDS], restrict_to_10k=restrict_to_10k)
    time = aware_time(frame["collection_timestamp"])
    frame["local_day"] = time.dt.tz_localize(None).dt.normalize()
    frame = frame.loc[frame["local_day"].notna()].copy()
    for field in DIET_FIELDS:
        # A genuine zero is retained, e.g. no logged alcohol.
        frame[field] = frame[field].where(frame[field].ge(0) & frame[field].lt(float("inf")))
    grouped = frame.groupby([*KEYS, "local_day"], as_index=False)
    total = grouped[DIET_FIELDS].sum(min_count=1)
    known = grouped[DIET_FIELDS].count()
    size = grouped.size()
    if not total[[*KEYS, "local_day"]].equals(known[[*KEYS, "local_day"]]):
        raise ValueError("Diet-day aggregation keys differ.")
    if not total[[*KEYS, "local_day"]].equals(size[[*KEYS, "local_day"]]):
        raise ValueError("Diet-day coverage keys differ.")
    for field in DIET_FIELDS:
        total[field] = total[field].where(known[field].eq(size["size"]))
    total["has_macros"] = total[MACROS].notna().all(axis=1) & total["calories_kcal"].gt(0)
    total["has_extended_nutrients"] = total["has_macros"] & total[DIET_FIELDS].notna().all(axis=1)
    return total


def sleep_hr_quality(frame):
    study_seconds = (frame["end"] - frame["start"]).dt.total_seconds()
    all_sleep = frame["total_sleep_time"]
    return (
        frame["night"].notna() & frame["quality_score_heart_rate"].between(90, 100)
        & study_seconds.gt(0) & all_sleep.gt(0) & all_sleep.le(study_seconds + 1)
    )


def weighted_sleep_hr(frame, quality):
    all_sleep = frame["total_sleep_time"]
    rem = frame["total_rem_sleep_time"]
    nrem = all_sleep - rem
    hr_rem = frame["heart_rate_mean_during_rem"]
    hr_nrem = frame["heart_rate_mean_during_nrem"]
    valid = quality & rem.gt(0) & nrem.gt(0) & hr_rem.between(20, 250) & hr_nrem.between(20, 250)
    return ((nrem * hr_nrem + rem * hr_rem) / all_sleep).where(valid)


def watchpat_nights(path, *, direct_hr=False):
    extra = [DIRECT_HR, "collection_timestamp"] if direct_hr else []
    frame = read(path, ["night", "study_start_time", "study_end_time", *SLEEP_FIELDS, *extra],
                 restrict_to_10k=direct_hr)
    frame["start"] = aware_time(frame["study_start_time"])
    frame["end"] = aware_time(frame["study_end_time"])
    quality = sleep_hr_quality(frame)
    if direct_hr:
        direct = pd.to_numeric(frame[DIRECT_HR], errors="coerce")
        collection_day = aware_time(frame["collection_timestamp"]).dt.tz_localize(None).dt.normalize()
        start_day = frame["start"].dt.tz_localize(None).dt.normalize()
        frame["target_bpm"] = direct.where(quality & direct.between(20, 250) & collection_day.eq(start_day))
    else:
        frame["target_bpm"] = weighted_sleep_hr(frame, quality)
    # Derive the local date from actual study start, then take the prior calendar
    # day. The explicit date boundary keeps all predictors strictly prior to study start.
    frame["night_day"] = frame["start"].dt.tz_localize(None).dt.normalize()
    frame = frame.loc[frame["night_day"].notna()]
    # Exclude ambiguous duplicate nights, including one valid and one invalid export.
    frame = frame.loc[~frame.duplicated([*KEYS, "night_day"], keep=False)]
    frame = frame.loc[frame["target_bpm"].notna()].copy()
    frame["local_day"] = frame["night_day"] - pd.Timedelta(days=1)
    previous = frame[[*KEYS, "night_day", "end", "target_bpm"]].rename(
        columns={"night_day": "local_day", "end": "prior_end", "target_bpm": "prior_bpm"}
    )
    joined = frame.merge(previous, on=[*KEYS, "local_day"], how="left", validate="one_to_one")
    joined["has_prior_sleep"] = joined["prior_end"].lt(joined["start"]) & joined["prior_bpm"].notna()
    return joined


def aggregate_count(size):
    return int(size) if size == 0 or size >= 5 else None


def split(person):
    code = int.from_bytes(hashlib.sha256(f"{NAMESPACE}:{person}".encode()).digest()[:8], "big") % 100
    return "train" if code < 70 else ("validation" if code < 85 else "test")


def measures(frame):
    return {"nights": aggregate_count(len(frame)), "people": aggregate_count(frame[PERSON].nunique())}


def source_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def collection_calendar_audit(nights, field):
    if field not in nights:
        return {"status": "field_unavailable"}
    clock = nights[field]
    if isinstance(clock.dtype, pd.DatetimeTZDtype):
        day = aware_time(clock).dt.tz_localize(None).dt.normalize()
    elif field == "collection_date" and not pd.api.types.is_numeric_dtype(clock):
        day = pd.to_datetime(clock, errors="coerce")
        if not pd.api.types.is_datetime64_any_dtype(day) or isinstance(day.dtype, pd.DatetimeTZDtype):
            return {"status": "unsupported_collection_date"}
        day = day.dt.normalize()
    else:
        return {"status": "timestamp_timezone_unavailable"}
    start_day = nights["night_day"]
    noon_day = (nights["start"].dt.tz_localize(None) - pd.Timedelta(hours=12)).dt.normalize()
    comparable = day.notna()
    return {
        "status": "compared",
        "comparable": measures(nights.loc[comparable]),
        "earlier_than_start_day": measures(nights.loc[comparable & day.lt(start_day)]),
        "later_than_start_day": measures(nights.loc[comparable & day.gt(start_day)]),
        "agrees_with_start_calendar_day": measures(nights.loc[comparable & day.eq(start_day)]),
        "agrees_with_noon_shifted_start_day": measures(nights.loc[comparable & day.eq(noon_day)]),
    }


def audit_hr_labels(root):
    """Compare measurement constructions without opening the linked food or fitting models."""
    path = root / SLEEP
    before = path.stat()
    digest = source_digest(path)
    fields = set(pq.read_schema(path).names)
    optional = [name for name in (DIRECT_HR, *COLLECTION_FIELDS, "cohort") if name in fields]
    nights = read(path, ["night", "study_start_time", "study_end_time", *SLEEP_FIELDS, *optional])
    if "cohort" in optional:
        nights = nights.loc[nights["cohort"].astype("string").str.strip().str.casefold().eq("10k")].copy()
    nights["start"] = aware_time(nights["study_start_time"])
    nights["end"] = aware_time(nights["study_end_time"])
    nights["night_day"] = nights["start"].dt.tz_localize(None).dt.normalize()
    dated = nights.loc[nights["night_day"].notna()]
    duplicate = dated.duplicated([*KEYS, "night_day"], keep=False)
    clean = dated.loc[~duplicate].copy()
    quality = sleep_hr_quality(clean)
    weighted_values = weighted_sleep_hr(clean, quality)
    weighted = weighted_values.notna()
    result = {
        "task_id": "next_night_sleep",
        "variant_id": "posix_10k_direct_vs_weighted_sleep_hr_source_audit",
        "status": "aggregate_hr_label_audit_only",
        "aggregate_only": True,
        "source": SLEEP,
        "source_sha256": digest,
        "cohort_bound_by": "explicit 10K field and source path" if "cohort" in optional else "10K source path",
        "comparison_policy": "Same nonduplicate participant-stage/start dates. Shared duration and HR quality screen.",
        "source_fields_present": {name: name in fields for name in (DIRECT_HR, *COLLECTION_FIELDS)},
        "counts": {
            "canonical_stages": measures(nights),
            "excluded_ambiguous_dated_rows": measures(dated.loc[duplicate]),
            "unambiguous_dated_rows": measures(clean),
            "passes_shared_hr_quality": measures(clean.loc[quality]),
            "passes_weighted_target": measures(clean.loc[weighted]),
        },
        "calendar_alignment": {name: collection_calendar_audit(clean, name) for name in COLLECTION_FIELDS},
        "direct_minus_weighted_bpm": None,
    }
    if DIRECT_HR in fields:
        direct = pd.to_numeric(clean[DIRECT_HR], errors="coerce")
        plausible_direct = direct.between(20, 250)
        valid_direct = quality & plausible_direct
        both = valid_direct & weighted
        result["counts"].update({
            "plausible_direct_before_hr_quality": measures(clean.loc[plausible_direct]),
            "passes_direct_target": measures(clean.loc[valid_direct]),
            "direct_only": measures(clean.loc[valid_direct & ~weighted]),
            "weighted_only": measures(clean.loc[weighted & ~valid_direct]),
            "paired_labels": measures(clean.loc[both]),
        })
        if clean.loc[both, PERSON].nunique() >= 20:
            delta = direct.loc[both] - weighted_values.loc[both]
            absolute = delta.abs()
            result["direct_minus_weighted_bpm"] = {
                "mean_signed": float(delta.mean()),
                "mean_absolute": float(absolute.mean()),
                "absolute_quantiles": {f"p{q}": float(absolute.quantile(q / 100)) for q in (50, 95, 99)},
                "fraction_within_bpm": {str(tol): float(absolute.le(tol).mean()) for tol in (.01, .1, 1.)},
            }
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_dev, before.st_ino) != (
        after.st_size, after.st_mtime_ns, after.st_dev, after.st_ino
    ):
        raise ValueError("WatchPAT source changed during label verification.")
    return result


def split_counts(frame):
    return {
        name: measures(frame.loc[frame["split"].eq(name)])
        for name in ("train", "validation", "test")
    }


def participant_bootstrap(test, predictions, contrasts, draws):
    import numpy as np

    y = test["target_bpm"].to_numpy()
    centered = y - y.mean()
    summary = pd.DataFrame({
        PERSON: test[PERSON].to_numpy(),
        "n": 1.0,
        "sum": centered,
        "square": centered ** 2,
        **{name: (y - values) ** 2 for name, values in predictions.items()},
    }).groupby(PERSON, sort=True).sum()
    columns = list(predictions)
    grouped = summary[["n", "sum", "square", *columns]].to_numpy()

    def scores(totals):
        observations, first, second = totals[:3]
        variance = second - first ** 2 / observations
        return (1 - totals[3:] / variance) if variance > 0 else None

    def deltas(metrics):
        named = dict(zip(columns, metrics))
        return np.array([sum(named[name] * weight for name, weight in terms.items())
                         for terms in contrasts.values()])

    point = scores(grouped.sum(axis=0))
    if point is None:
        return None
    point_deltas = deltas(point)
    rng = np.random.default_rng(20261202)
    bootstraps = []
    for _ in range(draws):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        metrics = scores(grouped[selected].sum(axis=0))
        if metrics is not None:
            bootstraps.append(deltas(metrics))
    if len(bootstraps) < max(1000, int(draws * .95)):
        return None
    bounds = np.quantile(bootstraps, [.005, .995], axis=0)
    return {
        "scores_r2": dict(zip(columns, point.tolist())),
        "contrasts": {
            name: {"delta_r2": float(point_deltas[i]), "interval_99": bounds[:, i].tolist()}
            for i, name in enumerate(contrasts)
        },
        "valid_cluster_draws": len(bootstraps),
    }


def trained_contrast(frame, panels, contrasts, draws):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    counts = split_counts(frame)
    support = {"train": 30, "validation": 20, "test": 30}
    if any((counts[name]["people"] or 0) < minimum for name, minimum in support.items()):
        return {"status": "insufficient_participants", "split_counts": counts}
    train, validation, test = (
        frame.loc[frame["split"].eq(name)] for name in ("train", "validation", "test")
    )
    if any(part["target_bpm"].nunique() < 2 for part in (train, validation, test)):
        return {"status": "constant_outcome", "split_counts": counts}

    def design(part, fields):
        data = part[fields].copy()
        diet_fields = [name for name in fields if name in MACROS]
        data[diet_fields] = np.log1p(data[diet_fields])
        if data.isna().to_numpy().any():
            raise ValueError("The matched cohort has missing predictor values.")
        return data

    settings = {}
    predictions = {}
    with threadpool_limits(limits=1):
        for name, fields in panels.items():
            x_train, x_validation, x_test = (design(part, fields) for part in (train, validation, test))
            candidates = []
            for penalty in (.01, .1, 1.0, 10.0, 100.0, 1000.0):
                model = make_pipeline(StandardScaler(), Ridge(alpha=penalty))
                model.fit(x_train, train["target_bpm"])
                validation_r2 = r2_score(validation["target_bpm"], model.predict(x_validation))
                candidates.append((validation_r2, penalty, model))
            _, penalty, selected = max(candidates, key=lambda row: row[:2])
            settings[name] = penalty
            predictions[name] = selected.predict(x_test)
    if "model_over_prior_carry" in contrasts:
        predictions["prior_carry"] = test["prior_bpm"].to_numpy()
    result = participant_bootstrap(test, predictions, contrasts, draws)
    if result is None:
        return {"status": "insufficient_bootstrap_variation", "split_counts": counts}
    return {
        "status": "scored",
        "split_counts": counts,
        "features": panels,
        "ridge_penalty_by_arm": settings,
        **result,
    }


def run(root, score=False, draws=4000, *, direct_hr=False):
    paths = [root / SLEEP, root / DIET]
    source_before = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}
    source_hashes = {name: source_digest(root / name) for name in (SLEEP, DIET)} if score else None
    diet = diet_days(root / DIET, restrict_to_10k=direct_hr)
    nights = watchpat_nights(root / SLEEP, direct_hr=direct_hr)
    joined = nights.merge(
        diet[[*KEYS, "local_day", *MACROS, "has_macros", "has_extended_nutrients"]],
        on=[*KEYS, "local_day"], how="left", validate="one_to_one",
    )
    macro_nights = joined.loc[joined["has_macros"].eq(True)].copy()
    macro_nights["split"] = macro_nights[PERSON].map(split)
    both = macro_nights.loc[macro_nights["has_prior_sleep"]].copy()
    result = {
        "task_id": "next_night_sleep",
        "variant_id": ("posix_10k_direct_watchpat_hr" if direct_hr else "posix_10k_diet_prior_sleep_eligibility"),
        "status": "aggregate_preflight_only",
        "relation_to_original": "variant",
        "sources": [SLEEP, DIET],
        "unit": "one unambiguous participant-stage/night",
        "target": ("WatchPAT heart_rate_mean_during_sleep, bpm" if direct_hr
                   else "duration-weighted NREM and REM mean sleeping HR, bpm"),
        "time_policy": "study starts in Asia/Jerusalem; food is from the prior local calendar day; "
        "prior night ends strictly before target study start",
        "split_namespace": NAMESPACE,
        "counts": {
            "watchpat_quality_and_identity": measures(nights),
            "has_macros": measures(macro_nights),
            "has_extended_nutrients": measures(joined.loc[joined["has_extended_nutrients"].eq(True)]),
            "has_prior_sleep": measures(joined.loc[joined["has_prior_sleep"]]),
            "paired_all_arms": measures(both),
            "split_counts_diet_only": split_counts(macro_nights),
            "split_counts_diet_and_prior": split_counts(both),
        },
    }
    if direct_hr:
        result["time_policy"] += "; collection day must agree with actual start day"
        result["source_population"] = "10K cohort in both input indexes"
    if score:
        base_panels = {"energy": ["calories_kcal"], "macro": list(MACROS)}
        panels = {**base_panels,
                  "energy_prior": [*base_panels["energy"], "prior_bpm"],
                  "macro_prior": [*base_panels["macro"], "prior_bpm"]}
        diet_effect = {"macro_added_on_energy": {"macro": 1, "energy": -1}}
        joined_effects = {
            **diet_effect,
            "macro_added_with_prior": {"macro_prior": 1, "energy_prior": -1},
            "prior_added_on_energy": {"energy_prior": 1, "energy": -1},
            "prior_added_on_macro": {"macro_prior": 1, "macro": -1},
            "model_over_prior_carry": {"energy_prior": 1, "prior_carry": -1},
            "macro_by_prior_interaction": {
                "macro_prior": 1, "energy_prior": -1, "macro": -1, "energy": 1,
            },
        }
        main = trained_contrast(macro_nights, base_panels, diet_effect, draws)
        secondary = trained_contrast(both, panels, joined_effects, draws)
        result.update({
            "variant_id": ("posix_10k_direct_watchpat_hr" if direct_hr else "posix_10k_diet_prior_sleep_carry_check"),
            "status": "scored" if any(row["status"] == "scored" for row in (main, secondary))
            else "insufficient_support",
            "source_sha256": source_hashes,
            "inference": "paired fixed-model 99% intervals by participant-cluster bootstrap, "
            "per-night R2, conditional on the staged cohort; each arm is Ridge with a validation-selected penalty",
            "primary": main,
            "secondary": secondary,
        })
    source_after = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}
    if source_before != source_after:
        raise ValueError("Source changed during evaluation.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score", action="store_true")
    mode.add_argument("--audit-hr-labels", action="store_true")
    parser.add_argument("--direct-hr", action="store_true")
    parser.add_argument("--draws", default=4000, type=int)
    args = parser.parse_args()
    if args.output.exists() or (not args.audit_hr_labels and args.draws < 1000):
        parser.error("Use a fresh lab aggregate output filename and at least 1000 bootstrap draws.")
    try:
        result = (audit_hr_labels(args.pheno_root) if args.audit_hr_labels
                  else run(args.pheno_root, args.score, args.draws, direct_hr=args.direct_hr))
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, KeyError, TypeError, ValueError):
        parser.error("The protected source or timestamp contract failed.")


if __name__ == "__main__":
    main()
