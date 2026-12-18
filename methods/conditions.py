"""Run input masking, availability, sample size, population and fusion experiments."""

import hashlib

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from evaluation import arm_key, assess, metric_values
from methods.cohorts import AVAILABILITY, LEARNERS, SPLITS, half_sample
from methods.models import fit_arm


def history_mask_experiment(cohorts, fields, previous, cats, kind, metric, draws, seed, margin):
    train, val, test = (cohorts[part] for part in SPLITS)
    marker = "__history_obscured"
    fill = train[previous].median()

    def mask_history(frame, fraction, group):
        target_count = round(fraction * len(frame))
        ranks = frame["participant_id"].map(
            lambda person: hashlib.sha256(f"benchmark-history-mask-v1:{seed}:{group}:{person}".encode()).digest()
        )
        hidden = ranks.sort_values(kind="stable").index[:target_count]
        result = frame.assign(**{marker: 0})
        for field in previous:
            result.loc[hidden, field] = fill[field]
        result.loc[hidden, marker] = 1
        return result

    clean_training = mask_history(train, 0, "train")
    masked_training = mask_history(train, .30, "train")
    clean_testing = mask_history(test, 0, "test")
    masked_testing = mask_history(test, .30, "test")
    validation = mask_history(val, .30, "validation")
    paired_test = pd.concat([clean_testing, masked_testing], ignore_index=True)
    predictions, settings = {}, {}
    for level, training in (("clean", clean_training), ("masked", masked_training)):
        options, selected = fit_arm(
            training, validation, paired_test, fields + [marker], cats, kind, "linear", metric, seed,
        )
        predictions[f"{level}_train/clean_test"] = options[:len(test)]
        predictions[f"{level}_train/masked_test"] = options[len(test):]
        settings[level] = selected
    cc, cm = "clean_train/clean_test", "clean_train/masked_test"
    mc, mm = "masked_train/clean_test", "masked_train/masked_test"
    definitions = {
        "history_mask:test_damage_clean_training": {cm: 1, cc: -1},
        "history_mask:train_gain_masked_test": {mm: 1, cm: -1},
        "history_mask:train_gain_clean_test": {mc: 1, cc: -1},
        "history_mask:train_by_test": {mm: 1, cm: -1, mc: -1, cc: 1},
    }
    scores, contrasts, completed = assess(
        test["target"].to_numpy(), predictions, definitions, metric, draws, seed + 100, margin,
    )
    return scores, contrasts, settings, completed, {
        "masked_n": {name: round(.30 * len(cohort)) for name, cohort in zip(SPLITS, (train, val, test))},
        "mask_seed": seed,
        "policy": "30% of each split selected independently of observed values by ordered participant hashes",
        "imputation": "numeric medians of complete training history; same fill across all arms",
        "validation": "same 30% masked participant cohort for both training conditions",
    }


def availability_experiment(cohorts, baseline, observed_panel, cats, kind, metric, draws, seed, margin):
    optional = [name for name in observed_panel if name not in baseline]
    training = cohorts["train"]
    fill = training.loc[training[AVAILABILITY].eq(1), optional].median()
    train, val, test = (cohorts[role].fillna(fill.to_dict()) for role in SPLITS)
    arms = {
        "baseline": baseline,
        "flag": baseline + [AVAILABILITY],
        "values": observed_panel,
        "both": observed_panel + [AVAILABILITY],
    }
    contrasts, predictions, settings = {}, {}, {}
    for family in LEARNERS:
        names = {arm: f"{arm}/{family}" for arm in arms}
        for arm, columns in arms.items():
            key = names[arm]
            predictions[key], settings[key] = fit_arm(train, val, test, columns, cats, kind, family, metric, seed)
        baseline_key, flag, values, both = (names[arm] for arm in arms)
        contrasts.update({
            f"availability:flag_only/{family}": {flag: 1, baseline_key: -1},
            f"availability:values_over_flag/{family}": {both: 1, flag: -1},
            f"availability:flag_with_values/{family}": {both: 1, values: -1},
            f"availability:values_by_flag/{family}": {both: 1, values: -1, flag: -1, baseline_key: 1},
        })
    scores, paired, completed = assess(
        test["target"].to_numpy(), predictions, contrasts, metric, draws, seed + 100, margin,
    )
    metadata = {
        "optional_features": optional,
        "definition": "whole numeric block is available after source, value and timing checks",
        "missing_values": "replace the unavailable block with medians of observed training values",
        "test_cohort": "all labeled participants with valid baseline covariates, irrespective of availability",
    }
    return scores, paired, settings, completed, metadata


def availability_routing(cohorts, baseline, observed_panel, cats, kind, metric, draws, seed, margin):
    train, val, test = (cohorts[role] for role in SPLITS)
    optional = [field for field in observed_panel if field not in baseline]
    fill = train.loc[train[AVAILABILITY].eq(1), optional].median().to_dict()
    pooled_frames = [part.fillna(fill) for part in (train, val, test)]
    strata = {
        state: [part[AVAILABILITY].eq(state).to_numpy() for part in (train, val, test)]
        for state in (0, 1)
    }
    predictions, contrasts, settings = {}, {}, {}
    for family in LEARNERS:
        pooled, routed = f"pooled/{family}", f"separate/{family}"
        predictions[pooled], settings[pooled] = fit_arm(
            *pooled_frames, observed_panel + [AVAILABILITY], cats, kind, family, metric, seed,
        )
        predictions[routed] = np.empty_like(predictions[pooled])
        for state, fields in ((0, baseline), (1, observed_panel)):
            subset = [part.loc[mask] for part, mask in zip((train, val, test), strata[state])]
            prediction, setting = fit_arm(*subset, fields, cats, kind, family, metric, seed)
            predictions[routed][strata[state][2]] = prediction
            settings[f"{routed}/{state}"] = setting
        contrasts[f"availability_routing:separate_over_pooled/{family}"] = {routed: 1, pooled: -1}
    contrasts["availability_routing:routing_by_method"] = {
        "separate/boosting": 1, "pooled/boosting": -1,
        "separate/linear": -1, "pooled/linear": 1,
    }
    target = test["target"].to_numpy()
    scores, paired, completed = assess(target, predictions, contrasts, metric, draws, seed + 100, margin)
    by_state = {}
    for state, name in ((0, "unavailable"), (1, "present")):
        mask = strata[state][2]
        group_scores, group_contrasts, group_draws = assess(
            target[mask], {key: pred[mask] for key, pred in predictions.items()},
            contrasts, metric, draws, seed + 101 + state, margin,
        )
        by_state[name] = {
            "common_test_n": int(mask.sum()),
            "scores": group_scores,
            "paired_contrasts": group_contrasts,
            "valid_draws": group_draws,
        }
    return scores, paired, settings, completed, {
        "optional_features": optional,
        "pooled": "one model; training observed-block medians impute the missing block; indicator retained",
        "separate": "split each of train, validation and test by block availability",
        "test_cohort": "identical overall and within-state test rows for both strategies",
        "test_strata": by_state,
    }


def half_stability_experiment(cohorts, fields, cats, kind, metric, draws, seed, margin):
    train, val, test = (cohorts[part] for part in SPLITS)
    half_seeds = [seed + offset for offset in (0, 10, 20, 30, 40, 50, 60)]
    predictions, selected, contrasts = {}, {}, {}
    for size, sample in [
        ("full", train),
        *((f"half_{draw}", half_sample(train, kind, draw)) for draw in half_seeds),
    ]:
        for learner in LEARNERS:
            arm = arm_key("baseline", size, learner)
            predictions[arm], selected[arm] = fit_arm(sample, val, test, fields, cats, kind, learner, metric, seed)
    all_linear = arm_key("baseline", "full", "linear")
    all_boost = arm_key("baseline", "full", "boosting")
    mean_weights = {all_boost: 1., all_linear: -1.}
    for draw in half_seeds:
        half_linear = arm_key("baseline", f"half_{draw}", "linear")
        half_boost = arm_key("baseline", f"half_{draw}", "boosting")
        contrasts[f"baseline:size_by_method/{draw}"] = {
            all_boost: 1, all_linear: -1, half_boost: -1, half_linear: 1,
        }
        mean_weights.update({half_boost: -1. / len(half_seeds), half_linear: 1. / len(half_seeds)})
    contrasts["baseline:size_by_method_repeat_mean"] = mean_weights
    scores, comparisons, completed = assess(
        test["target"].to_numpy(), predictions, contrasts, metric, draws, seed + 100, margin,
    )
    return scores, comparisons, selected, completed, {
        "half_seeds": half_seeds,
        "scope": "selected on the earlier 2x2 screen; same validation and test, no independent confirmation",
    }


def age_composition_samples(train, seed):
    size = len(train) // 3
    median = float(train["age"].median())
    eligible = train.loc[train["age"].ge(median)]
    rng = np.random.default_rng(seed + 713)
    return {
        "population": train.iloc[np.sort(rng.choice(len(train), size=size, replace=False))],
        "older": eligible.iloc[np.sort(rng.choice(len(eligible), size=size, replace=False))],
    }, median


def age_composition_experiment(samples, val, test, fields, cats, kind, metric, draws, seed, margin):
    predictions, settings = {}, {}
    for population, sample in samples.items():
        for learner in LEARNERS:
            key = f"{population}/{learner}"
            predictions[key], settings[key] = fit_arm(sample, val, test, fields, cats, kind, learner, metric, seed)
    contrasts = {
        "age_composition:older_vs_population_linear": {"older/linear": 1, "population/linear": -1},
        "age_composition:older_vs_population_boosting": {"older/boosting": 1, "population/boosting": -1},
        "age_composition:composition_by_method": {
            "older/boosting": 1, "population/boosting": -1, "older/linear": -1, "population/linear": 1,
        },
    }
    scores, effects, completed = assess(
        test["target"].to_numpy(), predictions, contrasts, metric, draws, seed + 100, margin,
    )
    return scores, effects, settings, completed


def fusion_experiment(train, val, test, panels, cats, kind, metric, draws, seed, margin):
    base = panels["baseline"]
    both = panels["measurement"]
    added = [name for name in both if name not in base]
    combined = pd.concat([val, test], ignore_index=True)
    raw, settings = {}, {}
    for arm, fields in (("base", base), ("measurement_only", added), ("early", both)):
        raw[arm], settings[arm] = fit_arm(train, val, combined, fields, cats, kind, "linear", metric, seed)
    weights = np.linspace(0., 1., 21)
    choices = raw["base"][:, None] * (1. - weights) + raw["measurement_only"][:, None] * weights
    quality = metric_values(val["target"].to_numpy(), choices[:len(val)], metric)
    best = int(np.argmax(quality))
    predictions = {arm: raw[arm][len(val):] for arm in ("base", "measurement_only", "early")}
    predictions["late"] = choices[len(val):, best]
    contrast = {
        "fusion:late_over_early": {"late": 1, "early": -1},
        "fusion:late_over_base": {"late": 1, "base": -1},
        "fusion:early_over_base": {"early": 1, "base": -1},
    }
    scores, effects, completed = assess(
        test["target"].to_numpy(), predictions, contrast, metric, draws, seed + 100, margin,
    )
    return scores, effects, settings, completed, {"weight_of_measurement_only": float(weights[best])}


def evaluate_joint_selection(cohorts, fields, cats, *, seed, draws, preflight, threads, protocol):
    from methods.joint_selection import joint_selection_experiment

    if len(cohorts["train"]) < protocol["minimum_train"]:
        return {"status": "insufficient_support", "reason": "insufficient_eligible_training"}

    def fit(train, method):
        val, test = cohorts["validation"], cohorts["test"]
        if method == "tabicl":
            from methods.tabicl import fit_tabicl_arm

            return fit_tabicl_arm(train, val, test, fields, cats, "regression", "r2", seed)
        return fit_arm(train, val, test, fields, cats, "regression", method, "r2", seed)

    with threadpool_limits(limits=threads):
        result = joint_selection_experiment(
            cohorts, "regression", "r2", methods=tuple(protocol["methods"]), fit=fit, assess=assess,
            seed=seed, draws=draws, margin=protocol["equivalence_margin_r2"], preflight=preflight,
            minimum_n={"validation": protocol["minimum_validation"], "test": protocol["minimum_test"]},
        )
    return {
        **result,
        "sklearn_version": sklearn_version,
        "model_seed": seed,
        "bootstrap_unit": "matched test participants; fitted models and validation choices held fixed",
        "multiplicity": "pointwise; initial discovery within previously examined HPP",
        "primary_condition": protocol["primary_condition"],
        "equivalence_margin": protocol["equivalence_margin_r2"],
    }
