"""Matched training size, age mix and learner comparisons for the PhenoBench evaluator."""

import hashlib
from itertools import product

import numpy as np
import pandas as pd

SIZES = ("small", "large")
AGE_MIXES = ("reference", "older_enriched")
AGE_UNITS = 20
OLDER_SHIFT = 4


def arm_key(size, mix, method):
    return f"{size}/{mix}/{method}"


def age_ranked_positions(train, mask, seed):
    positions = np.flatnonzero(mask)
    people = train["participant_id"].iloc[positions]
    keyed = [
        (hashlib.sha256(f"joint-age-v1:{seed}:{person}".encode()).digest(), person, position)
        for person, position in zip(people, positions)
    ]
    return np.array([position for _, _, position in sorted(keyed)], dtype=int)


def training_subsets(train, seed, minimum_small_n):
    """Return four lab-resident training sets and their aggregate design facts."""
    required = {"participant_id", "age"}
    if not required.issubset(train.columns):
        return {}, {}, "numeric_age_and_participant_key_required"
    participants = train["participant_id"].astype("string")
    if participants.isna().any() or participants.eq("").any() or participants.duplicated().any():
        return {}, {}, "invalid_training_participant_key"
    ages = pd.to_numeric(train["age"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    if not len(ages) or not np.isfinite(ages).all():
        return {}, {}, "finite_training_age_required"

    median = float(np.median(ages))
    older = ages >= median
    older_n = int(older.sum())
    younger_n = len(older) - older_n
    natural_share = older_n / len(older)
    reference_units = int(np.floor(natural_share * AGE_UNITS + 0.5))
    enriched_units = reference_units + OLDER_SHIFT
    metadata = {
        "minimum_age_in_older_pool": median,
        "training_age_pool_counts": {"younger": younger_n, "older": older_n},
        "natural_older_share": natural_share,
        "sample_seed": seed,
        "sizing_policy": "Large uses floor of eligible training N / 3; small uses floor of large N / 2",
        "reference_policy": "Natural older share rounded to nearest five percentage points",
        "sample_matching": "One fixed participant order per age stratum; nested sizes and maximal age-mix overlap",
    }
    if younger_n == 0 or reference_units < 1 or enriched_units >= AGE_UNITS:
        return {}, metadata, "insufficient_overlap_for_twenty_point_age_shift"

    large_n = len(train) // 3
    small_n = large_n // 2
    if small_n < minimum_small_n:
        return {}, metadata, "insufficient_matched_small_training"

    # Round to nearest participant. Each age quota is monotone in total N,
    # giving exact nesting even when the rounded shares differ slightly.
    mixes = {"reference": reference_units, "older_enriched": enriched_units}
    quotas = {
        f"{size}/{mix}": (total, (total * units + AGE_UNITS // 2) // AGE_UNITS)
        for size, total in (("small", small_n), ("large", large_n))
        for mix, units in mixes.items()
    }
    if any(old > older_n or total - old > younger_n or old in (0, total)
           for total, old in quotas.values()):
        return {}, metadata, "insufficient_matched_age_stratum_support"
    older_order = age_ranked_positions(train, older, seed)
    younger_order = age_ranked_positions(train, ~older, seed)
    samples, counts = {}, {}
    overlap = {}
    for key, (total, old_count) in quotas.items():
        young_count = total - old_count
        indices = np.concatenate([younger_order[:young_count], older_order[:old_count]])
        samples[key] = train.iloc[indices]
        counts[key] = {"n": total, "older_n": old_count, "younger_n": young_count,
                       "older_share": old_count / total}
    for size, total in (("small", small_n), ("large", large_n)):
        overlap[size] = total - (quotas[f"{size}/older_enriched"][1] - quotas[f"{size}/reference"][1])
    metadata.update({
        "planned_older_shares": {mix: units / AGE_UNITS for mix, units in mixes.items()},
        "conditions": counts,
        "same_size_age_mix_overlap_n": overlap,
    })
    return samples, metadata, None


def factorial_contrasts(methods):
    """For each challenger vs linear, average over factors outside the contrast."""
    factors = {
        "training_size": (0,),
        "age_composition": (1,),
        "method": (2,),
        "size_by_composition": (0, 1),
        "size_by_method": (0, 2),
        "composition_by_method": (1, 2),
        "size_by_composition_by_method": (0, 1, 2),
    }
    cells = list(product(range(2), repeat=3))
    contrasts = {}
    anchor = "linear" if "linear" in methods else methods[0]
    for challenger in methods:
        if challenger == anchor:
            continue
        pair = (anchor, challenger)
        for label, axes in factors.items():
            denominator = 2 ** (3 - len(axes))
            terms = {}
            for cell in cells:
                sign = (-1) ** sum(cell[axis] == 0 for axis in axes)
                key = arm_key(SIZES[cell[0]], AGE_MIXES[cell[1]], pair[cell[2]])
                terms[key] = sign / denominator
            contrasts[f"joint_selection:fixed_family/{challenger}_vs_{anchor}/{label}"] = terms
    return contrasts


def support_problem(cohorts, samples, kind, minimum_n, minimum_class_n):
    held_out = [cohorts["validation"], cohorts["test"]]
    if any(len(cohorts[role]) < minimum_n[role] for role in ("validation", "test")):
        return "insufficient_shared_validation_or_test"
    frames = [*samples.values(), *held_out]
    if kind == "regression":
        return "constant_regression_label_in_joint_design" if any(
            frame["target"].nunique() < 2 for frame in frames
        ) else None
    labels = set(cohorts["train"]["target"])
    if len(labels) < 2:
        return "one_training_class"
    for frame in frames:
        counts = frame["target"].value_counts()
        if set(counts.index) != labels or counts.min() < minimum_class_n:
            return "insufficient_class_support_in_joint_design"
    return None


def practical_inference(effect, changed, margin):
    if not changed:
        return "same_family"
    interval = effect["ci99_pointwise"]
    if interval is None:
        return "interval_unavailable"
    low, high = interval
    if low > margin:
        return "gain_above_margin"
    if high < -margin:
        return "loss_above_margin"
    if -margin < low and high < margin:
        return "equivalent_within_margin"
    return "inconclusive_at_margin"


def joint_selection_experiment(
    cohorts, kind, metric, *, methods=("linear", "boosting"), fit=None, assess=None,
    seed, draws, margin, preflight=False, minimum_n=None, minimum_class_n=5,
):
    """Score paired 2 × 2 training subsets crossed with every supplied learner.

    Cohorts follow score_matrix.prepare. fit(train_subset, method) returns
    test predictions in common test order and aggregate settings with the
    validation score. assess follows score_matrix.assess. A family selected
    in the large reference cell is compared against family reselection in
    each cell, with both families fitted using that cell's identical train
    participants. Validation always chooses the family. The separate fixed
    family contrasts cross each challenger and linear as two-level factorials.
    No participant rows, ranks, predictions or vectors appear in the result.
    """
    methods = tuple(methods)
    if len(methods) < 2 or any(
        not isinstance(method, str) or not method or "/" in method or method.startswith("@") for method in methods
    ) or len(set(methods)) != len(methods):
        raise ValueError("Joint selection requires at least two distinct named learner families.")
    bounds = {"half": 20, "validation": 20, "test": 30}
    requested = {} if minimum_n is None else minimum_n
    if not isinstance(requested, dict) or not set(requested).issubset(bounds) or any(
        type(value) is not int or value < 2 for value in requested.values()
    ):
        raise ValueError("Invalid sample support thresholds for joint selection.")
    if type(minimum_class_n) is not int or minimum_class_n < 2:
        raise ValueError("Invalid class support threshold for joint selection.")
    bounds.update(requested)

    samples, design, problem = training_subsets(cohorts["train"], seed, bounds["half"])
    design.update({
        "validation_n": len(cohorts["validation"]),
        "test_n": len(cohorts["test"]),
        "methods_in_tie_break_order": list(methods),
        "reference_selection_condition": "large/reference",
        "selection_scope": "Common validation; family reuse and reselection are compared within the same cell",
        "fixed_family_anchor": "linear" if "linear" in methods else methods[0],
        "minimum_n": {"small": bounds["half"], "validation": bounds["validation"], "test": bounds["test"]},
        "minimum_class_n": minimum_class_n if kind != "regression" else None,
    })
    if problem is None:
        problem = support_problem(cohorts, samples, kind, bounds, minimum_class_n)
    result = {"joint_selection": design}
    if problem is not None:
        return {**result, "status": "insufficient_support", "reason": problem}
    if preflight:
        return {**result, "status": "preflight_ready"}
    if not callable(fit) or not callable(assess):
        raise ValueError("Joint selection scoring requires a fit callback and the paired assessor.")

    test_target = cohorts["test"]["target"].to_numpy()
    predictions, settings, winners = {}, {}, {}
    for condition, sample in samples.items():
        for method in methods:
            key = f"{condition}/{method}"
            raw, selected = fit(sample, method)
            pred = np.asarray(raw)
            validation_score = float(selected["validation_score"])
            if pred.shape != test_target.shape or not np.isfinite(pred).all() or not np.isfinite(validation_score):
                raise ValueError("Joint selection requires finite validation scores and aligned test predictions.")
            predictions[key] = pred
            settings[key] = {
                "train_n": len(sample),
                "validation_score": validation_score,
                "settings": selected.get("settings", {}),
            }
        winners[condition] = max(methods, key=lambda method: settings[f"{condition}/{method}"]["validation_score"])

    reference = winners["large/reference"]
    contrasts = factorial_contrasts(methods)
    decisions = {}
    for condition, winner in winners.items():
        picked = f"{condition}/{winner}"
        transferred = f"{condition}/{reference}"
        if picked == transferred:
            transferred = f"{condition}/@reference_reuse"
            predictions[transferred] = predictions[picked]
            settings[transferred] = settings[picked].copy()
        label = f"joint_selection:adaptation_gain/{condition}"
        contrasts[label] = {picked: 1, transferred: -1}
        decisions[condition] = {
            "validation_selected_method": winner,
            "reference_selected_method": reference,
            "selected_arm": picked,
            "reference_arm": transferred,
            "gain_contrast": label,
            "method_changed": winner != reference,
        }
    scores, effects, completed = assess(test_target, predictions, contrasts, metric, draws, seed + 100, margin)
    test_older = cohorts["test"]["age"].to_numpy() >= design["minimum_age_in_older_pool"]
    for decision in decisions.values():
        picked, transferred = decision["selected_arm"], decision["reference_arm"]
        effect = effects[decision["gain_contrast"]]
        decision["validation_gain"] = settings[picked]["validation_score"] - settings[transferred]["validation_score"]
        decision["selected_test_score"] = scores[picked][metric]
        decision["reference_test_score"] = scores[transferred][metric]
        decision["practical_inference_ci99"] = practical_inference(effect, decision["method_changed"], margin)
        if metric == "r2":
            errors = {arm: np.abs(predictions[arm] - test_target) for arm in (picked, transferred)}
            strata = {}
            for group, mask in (("younger", ~test_older), ("older", test_older)):
                count = int(mask.sum())
                strata[group] = {"n": count}
                if count:
                    selected_mae = float(errors[picked][mask].mean())
                    reference_mae = float(errors[transferred][mask].mean())
                    strata[group].update({
                        "selected_mae": selected_mae, "reference_mae": reference_mae,
                        "reduction_in_mae": reference_mae - selected_mae,
                    })
            decision["age_strata_mae_descriptive"] = strata
    design.update({
        "reference_selected_method": reference,
        "decisions": decisions,
        "interval_scope": "Paired pointwise test bootstrap conditional on selected fits and training draws",
        "bootstrap_seed": seed + 100,
        "practical_margin": margin,
    })
    return {
        **result,
        "status": "scored",
        "scores": scores,
        "paired_contrasts": effects,
        "selected_models": settings,
        "bootstrap_seed": seed + 100,
        "valid_draws": completed,
    }
