"""Compare training labels from one or two readings on a fixed test target."""

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from evaluation import assess
from methods.cohorts import (
    LEARNERS,
    OPTIONAL_TEXT,
    REQUIRED_TEXT,
    SPLITS,
    InputError,
    half_sample,
    normalize_spec,
    prepare,
)
from methods.models import fit_arm

READINGS = ("reading_one", "reading_two")
SEED = 20261202
HALF_SEEDS = tuple(range(SEED, SEED + 5))
MINIMUM_N = {"train": 240, "validation": 100, "test": 100}


def repeat_contrasts(half_seeds):
    contrasts = {}
    for family in LEARNERS:
        first = f"full/first/{family}"
        both = f"full/mean_pair/{family}"
        contrasts[f"repeat_labels:label_at_full/{family}"] = {both: 1, first: -1}
        contrasts[f"repeat_labels:equal_reading_budget/{family}"] = {
            **{f"half_{seed}/mean_pair/{family}": 1 / len(half_seeds) for seed in half_seeds},
            first: -1,
        }
    contrasts["repeat_labels:label_by_method"] = {
        "full/mean_pair/boosting": 1,
        "full/first/boosting": -1,
        "full/mean_pair/linear": -1,
        "full/first/linear": 1,
    }
    return contrasts


def practical_decision(contrast, margin):
    interval = contrast["ci99_pointwise"]
    if interval is None:
        return "insufficient_interval_support"
    if interval[0] > margin:
        return "practical_gain"
    if interval[1] < -margin:
        return "practical_loss"
    if contrast["within_equivalence_margin"]:
        return "practical_equivalence"
    return "inconclusive"


def evaluate_repeat_labels(frame, spec, *, preflight, draws, half_seeds=HALF_SEEDS):
    """Use an identical supplied reference in validation and test for every arm.

    Both alternative training targets come from the two reading columns. The
    reference may average more nights than the two available to the train arms.
    """
    if not half_seeds or any(type(seed) is not int or seed < 0 for seed in half_seeds) or len(set(half_seeds)) != len(half_seeds):
        raise InputError("Specify distinct nonnegative integer seeds for the half samples.")
    kind, metric, panels, cats, dates, carry = normalize_spec(spec)
    fields = panels["baseline"]
    if kind != "regression" or set(panels) != {"baseline"} or set(fields).intersection(READINGS):
        raise InputError("Repeated labels require a regression baseline panel excluding both readings.")
    if not frame.columns.is_unique or not set((*READINGS, "target")).issubset(frame.columns):
        raise InputError("Provide two separate readings and one common reference target per participant.")
    margin = spec.get("equivalence_margin", 0.02)
    if not isinstance(margin, (int, float)) or not 0 < margin < 1 or type(draws) is not int or draws < 1:
        raise InputError("Provide a positive bootstrap draw count and an equivalence margin between zero and one.")
    values = frame[[*READINGS, "target"]].apply(pd.to_numeric, errors="coerce").astype(float)
    if not np.isfinite(values.to_numpy()).all():
        raise InputError("Every eligible participant must have two finite readings and a finite reference.")

    counts, cohorts, split_source, namespace = prepare(frame, spec, panels, cats, dates, carry)
    readings = values[list(READINGS)].set_index(frame["participant_id"].astype("string").str.strip())
    pair_mean = readings.mean(axis=1)
    pair_change = readings["reading_two"] - readings["reading_one"]
    train, validation, test = (cohorts[part] for part in SPLITS)
    trimmed = len(train) % 2
    if trimmed:
        drop_at = np.random.default_rng(SEED).integers(len(train))
        train = train.drop(train.index[drop_at])
    half_size = len(train) // 2
    repeat_info = {
        "training_labels": {"first": "reading_one", "mean_pair": "arithmetic mean of reading_one and reading_two"},
        "validation_and_test_labels": "Fixed source-supplied reference target shared by all arms.",
        "equal_reading_budget": {
            "full_first_readings": len(train),
            "each_half_mean_pair_readings": 2 * half_size,
            "half_seeds": list(half_seeds),
            "aggregation": "Average the R² scores from separate half samples.",
        },
        "mean_absolute_pair_difference": {
            part: float(cohort["participant_id"].map(pair_change.abs()).mean())
            if len(cohort) >= MINIMUM_N[part] else None
            for part, cohort in cohorts.items()
        },
        "mean_second_minus_first_reading": {
            part: float(cohort["participant_id"].map(pair_change).mean()) if len(cohort) >= MINIMUM_N[part] else None
            for part, cohort in cohorts.items()
        },
    }
    result = {key: spec[key] for key in (*REQUIRED_TEXT, *OPTIONAL_TEXT) if key in spec}
    result.update({
        "primary_metric": metric,
        "panel_columns": panels,
        "split_source": split_source,
        "split_namespace": namespace,
        "cohort_counts": counts,
        "train_counts": {"full": len(train), "half": half_size, "dropped_for_even": trimmed},
        "minimum_n": MINIMUM_N,
        "repeat_labels": repeat_info,
        "equivalence_margin": margin,
    })
    if len(train) < MINIMUM_N["train"]:
        return {**result, "status": "insufficient_support", "reason": "insufficient_full_training"}
    if any(len(cohorts[part]) < MINIMUM_N[part] for part in ("validation", "test")):
        return {**result, "status": "insufficient_support", "reason": "insufficient_validation_or_test"}

    full_first = train.assign(target=train["participant_id"].map(readings["reading_one"]))
    full_both = train.assign(target=train["participant_id"].map(pair_mean))
    training = {
        "full/first": full_first,
        "full/mean_pair": full_both,
        **{f"half_{seed}/mean_pair": half_sample(full_both, kind, seed) for seed in half_seeds},
    }
    if any(part["target"].nunique() < 2 for part in (*training.values(), validation, test)):
        return {**result, "status": "insufficient_support", "reason": "constant_regression_label"}
    if preflight:
        return {**result, "status": "preflight_ready"}

    predictions, settings = {}, {}
    with threadpool_limits(limits=1):
        for condition, sample in training.items():
            for family in LEARNERS:
                arm = f"{condition}/{family}"
                predictions[arm], settings[arm] = fit_arm(
                    sample, validation, test, fields, cats, kind, family, metric, SEED,
                )
    scores, contrasts, completed = assess(
        test["target"].to_numpy(), predictions, repeat_contrasts(half_seeds), metric, draws, SEED + 100, margin,
    )
    for contrast in contrasts.values():
        contrast["practical_decision"] = practical_decision(contrast, margin)
    return {
        **result,
        "status": "scored",
        "sklearn_version": sklearn_version,
        "model_seed": SEED,
        "bootstrap_seed": SEED + 100,
        "selected_models": settings,
        "scores": scores,
        "paired_contrasts": contrasts,
        "bootstrap_unit": "Paired test participants, with training samples and fitted models fixed.",
        "requested_draws": draws,
        "valid_draws": completed,
        "multiplicity": "Pointwise intervals for each prespecified contrast.",
    }
