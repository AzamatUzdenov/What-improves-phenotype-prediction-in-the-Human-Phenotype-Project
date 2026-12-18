"""Participant-paired scalar PhenoBench comparisons. Run scientific fits on Weizmann.

The caller supplies endpoint construction, source provenance and temporal eligibility.
Only cohort counts, settings, aggregate scores and contrasts are returned or saved.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SPLITS = ("train", "validation", "test")
SIZES = ("full", "half")
LEARNERS = ("linear", "boosting")
AVAILABILITY = "__optional_available"
REQUIRED_TEXT = (
    "task_id", "variant_id", "kind", "target_definition", "source_release",
    "source_route", "prediction_horizon", "relation_to_original",
)
OPTIONAL_TEXT = ("prior_exposure", "reference_track", "source_snapshot", "feature_time_policy")
DEFAULT_METRICS = {
    "regression": "r2", "binary": "roc_auc", "multiclass": "balanced_accuracy",
}
RELATIONS = ("original_definition", "variant")
HALF_STABILITY_TARGETS = {
    ("absolute_neutrophil_count", "same_visit_v1"),
    ("hba1c", "hmo_retrospective_six_day_cgm"),
    ("tsh", "hmo_v1_recovery_nearest_30d"),
}


class InputError(ValueError):
    """A configuration or source violation that can be reported safely."""


def columns(value, name, required=False):
    if not isinstance(value, list) or any(not isinstance(field, str) or not field for field in value):
        raise InputError(f"{name} must be a list of named columns.")
    if (required and not value) or len(value) != len(set(value)):
        raise InputError(f"{name} has no requested columns or has repeated columns.")
    return value


def normalize_spec(spec):
    if not isinstance(spec, dict) or any(
        not isinstance(spec.get(key), str) or not spec[key].strip() for key in REQUIRED_TEXT
    ):
        raise InputError("Required task, variant and provenance fields are absent or invalid.")
    kind = spec["kind"]
    if kind not in DEFAULT_METRICS or spec["relation_to_original"] not in RELATIONS:
        raise InputError("Unsupported task kind or relation to the PhenoBench task definition.")
    if any(field in spec and (not isinstance(spec[field], str) or not spec[field].strip())
           for field in OPTIONAL_TEXT):
        raise InputError("Optional provenance fields must be nonempty text.")
    metric = spec.get("metric", DEFAULT_METRICS[kind])
    if metric != DEFAULT_METRICS[kind] and not (kind == "binary" and metric == "balanced_accuracy"):
        raise InputError("Unsupported metric for the supplied endpoint type.")
    base = columns(spec.get("baseline_features"), "baseline_features", required=True)
    added = columns(spec.get("added_features", []), "added_features")
    cats = columns(spec.get("categorical_features", []), "categorical_features")

    history = spec.get("history")
    prior, timestamp_fields, carry = [], [], None
    if history is not None:
        if not isinstance(history, dict):
            raise InputError("History must supply both measurement times and prior features.")
        prior = columns(history.get("features"), "history.features", required=True)
        times = [history.get("time_column"), history.get("target_time_column")]
        reserved_names = {"participant_id", "target", "split"}
        if (any(not isinstance(value, str) or not value or value in reserved_names for value in times)
                or times[0] == times[1]):
            raise InputError("History requires distinct prior and target timestamp columns.")
        timestamp_fields = times
        carry = history.get("carry_column")
        if carry is not None and (carry not in prior or carry in cats or kind == "multiclass"):
            raise InputError("The optional carry column must be a numeric prior on a scalar target scale.")

    all_features = base + added + prior
    reserved = {"participant_id", "target", "split", AVAILABILITY, *timestamp_fields}
    if len(all_features) != len(set(all_features)) or reserved.intersection(all_features):
        raise InputError("Feature blocks must be disjoint and exclude IDs, target, split and timestamps.")
    if not set(cats).issubset(all_features):
        raise InputError("Categorical columns must appear in a feature block.")

    panels = {"baseline": base}
    if added:
        panels["measurement"] = base + added
    if prior:
        panels["history"] = base + prior
    if added and prior:
        panels["both"] = base + added + prior
    return kind, metric, panels, cats, timestamp_fields, carry


def split_assignment(participant, namespace):
    digest = hashlib.sha256(f"{namespace}:{participant}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    if bucket < 0.70:
        return "train"
    return "validation" if bucket < 0.85 else "test"


def prepare(frame, spec, panels, cats, timestamp_fields, carry, *, optional_panel=None):
    features = list(dict.fromkeys(field for panel in panels.values() for field in panel))
    selected = ["participant_id", "target"] + features + timestamp_fields
    if not frame.columns.is_unique or not set(selected).issubset(frame.columns):
        raise InputError("Lab table is missing declared columns or has repeated column names.")
    if "split" in frame:
        selected.append("split")
        scope = "supplied_participant_split"
    else:
        scope = "deterministic_common_hash_split"
    table = frame[selected].reset_index(drop=True).copy()
    person = table["participant_id"].astype("string").str.strip()
    if person.isna().any() or person.eq("").any() or person.duplicated().any():
        raise InputError("The table must contain one nonempty canonical identifier per participant.")
    table["participant_id"] = person
    namespace = spec.get("split_namespace")
    if not isinstance(namespace, str) or not namespace.strip():
        raise InputError("Provide the split namespace or documented split identifier.")
    if scope == "deterministic_common_hash_split":
        if spec.get("allow_hash_split") is not True:
            raise InputError("Without a supplied split, explicitly opt into the named common hash split.")
        table["split"] = person.map(lambda participant: split_assignment(participant, namespace))
    elif not table["split"].isin(SPLITS).all():
        raise InputError("Split labels must be train, validation or test.")

    labeled = table["target"].notna()
    parsed = pd.to_numeric(table["target"], errors="coerce")
    if not np.isfinite(parsed[labeled].to_numpy(dtype=float, na_value=np.nan)).all():
        raise InputError("Labeled targets must be finite numeric values.")
    table = table.loc[labeled].copy()
    table["target"] = parsed.loc[labeled].astype(float)
    if spec["kind"] == "binary" and not table["target"].isin([0.0, 1.0]).all():
        raise InputError("Binary labels must use numeric 0 and 1.")
    if spec["kind"] == "multiclass" and not table["target"].mod(1).eq(0).all():
        raise InputError("Multiclass labels must use integer codes.")

    numeric = [field for field in features if field not in cats]
    for field in numeric:
        table[field] = pd.to_numeric(table[field], errors="coerce")
    panel_eligible = {}
    for panel, fields in panels.items():
        valid = table[fields].notna().all(axis=1)
        numeric_panel = [field for field in fields if field in numeric]
        if numeric_panel:
            valid &= np.isfinite(table[numeric_panel].to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
        panel_eligible[panel] = valid

    ordered = pd.Series(True, index=table.index)
    if timestamp_fields:
        if any(pd.api.types.is_numeric_dtype(table[field]) for field in timestamp_fields):
            raise InputError("Convert numeric timestamps to datetime with an explicit source time unit.")
        prior, target = (
            pd.to_datetime(table[field], format="mixed", utc=True, errors="coerce")
            for field in timestamp_fields
        )
        ordered = prior.notna() & target.notna() & prior.lt(target)
        panel_eligible["history"] &= ordered
        if "both" in panel_eligible:
            panel_eligible["both"] &= ordered
        if carry is not None and spec["kind"] == "binary":
            if not table.loc[panel_eligible["history"], carry].isin([0, 1]).all():
                raise InputError("Binary carry-forward must be the same 0/1 endpoint at the prior time.")

    if optional_panel:
        observed = panel_eligible[optional_panel]
        optional_fields = [field for field in panels[optional_panel] if field not in panels["baseline"]]
        table[optional_fields] = table[optional_fields].astype(float).where(observed, np.nan, axis=0)
        table[AVAILABILITY] = observed.astype(int)
        common = panel_eligible["baseline"]
        if timestamp_fields:
            common = common & target.notna()
    else:
        common = pd.Series(True, index=table.index)
        for eligible in panel_eligible.values():
            common &= eligible
    counts, cohorts = {}, {}
    for group in SPLITS:
        role = table["split"].eq(group)
        counts[group] = {
            "labelled": int(role.sum()),
            "by_panel_before_matching": {name: int((role & valid).sum()) for name, valid in panel_eligible.items()},
            "common": int((role & common).sum()),
        }
        if timestamp_fields:
            counts[group]["valid_history_order"] = int((role & ordered).sum())
        if optional_panel:
            present = int((role & common & observed).sum())
            counts[group]["optional_present"] = present
            counts[group]["optional_unavailable"] = counts[group]["common"] - present
        cohort = table.loc[role & common].sort_values("participant_id").reset_index(drop=True)
        for field in cats:
            cohort[field] = cohort[field].astype(str)
        if spec["kind"] != "regression":
            cohort["target"] = cohort["target"].astype(int)
            counts[group]["common_class_counts"] = {
                str(label): int(count) for label, count in cohort["target"].value_counts(sort=False).items()
            }
        cohorts[group] = cohort
    return counts, cohorts, scope, namespace


def half_sample(train, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "regression":
        sample = rng.choice(len(train), size=len(train) // 2, replace=False)
    else:
        sample = np.concatenate([
            rng.choice(rows, size=len(rows) // 2, replace=False)
            for rows in train.groupby("target", sort=True).indices.values()
        ])
    return train.iloc[np.sort(sample)]


def eligibility_problem(cohorts, half, kind, min_counts, min_class_count):
    if len(half) < min_counts["half"]:
        return "insufficient_half_training"
    if any(len(cohorts[part]) < min_counts[part] for part in ("validation", "test")):
        return "insufficient_validation_or_test"
    if kind == "regression":
        if any(part["target"].nunique() < 2 for part in (half, cohorts["validation"], cohorts["test"])):
            return "constant_regression_label"
    else:
        labels = set(cohorts["train"]["target"])
        if len(labels) < 2:
            return "one_training_class"
        for part in (half, cohorts["validation"], cohorts["test"]):
            counts = part["target"].value_counts()
            if set(counts.index) != labels:
                return "class_absent_in_half_train_validation_or_test"
            if counts.min() < min_class_count:
                return "insufficient_class_support"
    return None


def candidates(kind, family, seed):
    if family == "linear":
        if kind == "regression":
            return [(Ridge(alpha=alpha), {"alpha": alpha}) for alpha in (0.1, 1.0, 10.0, 100.0)]
        return [
            (LogisticRegression(C=c, max_iter=1000, random_state=seed), {"C": c})
            for c in (0.1, 1.0, 10.0)
        ]
    estimator = HistGradientBoostingRegressor if kind == "regression" else HistGradientBoostingClassifier
    settings = [
        {
            "max_iter": 120, "max_leaf_nodes": leaves, "max_depth": 5,
            "min_samples_leaf": minimum, "l2_regularization": 1.0,
            "early_stopping": False, "random_state": seed,
        }
        for leaves, minimum in ((7, 8), (15, 15))
    ]
    return [(estimator(**setting), setting) for setting in settings]


def make_model(fields, cats, model):
    nominal = [field for field in fields if field in cats]
    numeric = [field for field in fields if field not in cats]
    steps = []
    if numeric:
        steps.append(("numeric", StandardScaler(), numeric))
    if nominal:
        steps.append(("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal))
    return make_pipeline(ColumnTransformer(steps, sparse_threshold=0.0), model)


def values(model, frame, fields, metric):
    features = frame[fields]
    if metric == "roc_auc":
        return model.predict_proba(features)[:, 1]
    return model.predict(features)


def metric_values(target, preds, metric):
    if metric == "r2":
        return 1 - np.square(preds - target[:, None]).sum(axis=0) / np.square(target - target.mean()).sum()
    if metric == "roc_auc":
        return np.array([roc_auc_score(target, column) for column in preds.T])
    return np.array([balanced_accuracy_score(target, column) for column in preds.T])


def fit_arm(train, val, test, fields, cats, kind, family, metric, seed):
    best = None
    y = val["target"].to_numpy()
    for estimator, setting in candidates(kind, family, seed):
        model = make_model(fields, cats, estimator)
        model.fit(train[fields], train["target"])
        validation = values(model, val, fields, metric)
        score = float(metric_values(y, validation[:, None], metric)[0])
        if best is None or score > best[0]:
            best = (score, model, setting)
    score, model, setting = best
    return values(model, test, fields, metric), {
        "train_n": len(train), "validation_score": score, "settings": setting,
    }


def arm_key(panel, size, family):
    return f"{panel}/{size}/{family}"


def make_contrasts(panels, carry):
    result = {}
    for panel in panels:
        full_l, full_b = (arm_key(panel, "full", family) for family in LEARNERS)
        half_l, half_b = (arm_key(panel, "half", family) for family in LEARNERS)
        result[f"{panel}:training_size_linear"] = {full_l: 1, half_l: -1}
        result[f"{panel}:training_size_boosting"] = {full_b: 1, half_b: -1}
        result[f"{panel}:method_at_full"] = {full_b: 1, full_l: -1}
        result[f"{panel}:method_at_half"] = {half_b: 1, half_l: -1}
        result[f"{panel}:size_by_method"] = {full_b: 1, half_b: -1, full_l: -1, half_l: 1}

    for factor in ("measurement", "history"):
        if factor not in panels:
            continue
        for family in LEARNERS:
            for size in SIZES:
                result[f"{factor}_over_baseline/{size}/{family}"] = {
                    arm_key(factor, size, family): 1, arm_key("baseline", size, family): -1,
                }
        result[f"{factor}_by_method/full"] = {
            arm_key(factor, "full", "boosting"): 1, arm_key("baseline", "full", "boosting"): -1,
            arm_key(factor, "full", "linear"): -1, arm_key("baseline", "full", "linear"): 1,
        }
    if "both" in panels:
        for family in LEARNERS:
            for size in SIZES:
                result[f"history_by_measurement/{size}/{family}"] = {
                    arm_key("both", size, family): 1, arm_key("history", size, family): -1,
                    arm_key("measurement", size, family): -1, arm_key("baseline", size, family): 1,
                }
    if carry is not None:
        for family in LEARNERS:
            result[f"model_over_carry/full/{family}"] = {arm_key("history", "full", family): 1, "carry": -1}
    return result


def bootstrap_scores(target, predictors, metric, draws, seed):
    rng = np.random.default_rng(seed)
    if metric == "r2":
        errors = np.square(predictors - target[:, None])
        for _ in range(draws):
            sample = rng.integers(len(target), size=len(target))
            sampled = target[sample]
            denominator = np.square(sampled - sampled.mean()).sum()
            if denominator > 0:
                yield 1 - errors[sample].sum(axis=0) / denominator
        return

    classes = [np.flatnonzero(target == label) for label in np.unique(target)]
    if metric == "balanced_accuracy":
        correct = predictors == target[:, None]
        for _ in range(draws):
            rates = [correct[rng.choice(rows, size=len(rows), replace=True)].mean(axis=0) for rows in classes]
            yield np.mean(rates, axis=0)
        return

    # For AUC use weighted Mann–Whitney with exact half-credit for score ties.
    # Bincount reuses fixed test score ranks and avoids sorting each bootstrap sample.
    ranks = [np.unique(scores, return_inverse=True)[1] for scores in predictors.T]
    levels = [int(rank.max()) + 1 for rank in ranks]
    controls, cases = classes
    denominator = len(controls) * len(cases)
    for _ in range(draws):
        with_controls = rng.choice(controls, size=len(controls), replace=True)
        with_cases = rng.choice(cases, size=len(cases), replace=True)
        scores = []
        for rank, count in zip(ranks, levels):
            negative = np.bincount(rank[with_controls], minlength=count)
            positive = np.bincount(rank[with_cases], minlength=count)
            favorable = positive @ (negative.cumsum() - negative / 2)
            scores.append(favorable / denominator)
        yield np.array(scores)


def assess(target, predictions, contrasts, metric, draws, seed, margin):
    names = list(predictions)
    predictors = np.column_stack([predictions[name] for name in names])
    scores = metric_values(target, predictors, metric)
    weights = np.array([[terms.get(name, 0) for terms in contrasts.values()] for name in names])
    deltas = scores @ weights
    boot = np.array([row @ weights for row in bootstrap_scores(target, predictors, metric, draws, seed)])
    cuts = np.quantile(boot, [0.005, 0.025, 0.975, 0.995], axis=0) if len(boot) else None
    comparisons = {}
    for column, (name, contrast) in enumerate(contrasts.items()):
        values_99 = cuts[[0, 3], column].tolist() if cuts is not None else None
        comparisons[name] = {
            "delta": float(deltas[column]),
            "weights": contrast,
            "ci95_pointwise": cuts[[1, 2], column].tolist() if cuts is not None else None,
            "ci99_pointwise": values_99,
            "within_equivalence_margin": (
                -margin < values_99[0] and values_99[1] < margin if values_99 is not None else None
            ),
        }

    results = {name: {metric: float(value)} for name, value in zip(names, scores)}
    for name, pred in predictions.items():
        if metric == "r2":
            error = pred - target
            results[name]["mae"] = float(np.abs(error).mean())
            results[name]["rmse"] = float(np.sqrt(np.square(error).mean()))
        elif metric == "roc_auc":
            results[name]["average_precision"] = float(average_precision_score(target, pred))
            results[name]["brier"] = float(np.square(pred - target).mean())
    return results, comparisons, len(boot)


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
    from joint_selection import joint_selection_experiment

    if len(cohorts["train"]) < protocol["minimum_train"]:
        return {"status": "insufficient_support", "reason": "insufficient_eligible_training"}

    def fit(train, method):
        val, test = cohorts["validation"], cohorts["test"]
        if method == "tabicl":
            from tabicl_arm import fit_tabicl_arm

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


def evaluate_task(frame, spec, *, seed=20261202, draws=1000, preflight=False, threads=1):
    """Run named contrasts on a validated, cluster-resident participant table."""
    kind, metric, panels, cats, dates, carry = normalize_spec(spec)
    if draws < 1 or threads < 1:
        raise InputError("Bootstrap draws and thread count must be positive.")
    bounds = {"half": 20, "validation": 20, "test": 30}
    requested = spec.get("minimum_n", {})
    if not isinstance(requested, dict) or not set(requested).issubset(bounds) or any(
        type(value) is not int or value < 2 for value in requested.values()
    ):
        raise InputError("Invalid support threshold.")
    bounds.update(requested)
    min_class = spec.get("minimum_class_n", 5)
    margin = spec.get("equivalence_margin", 0.02)
    if type(min_class) is not int or min_class < 2 or not isinstance(margin, (int, float)) or not 0 < margin < 1:
        raise InputError("Invalid class or equivalence threshold.")

    experiment = os.environ.get("PHENOBENCH_EVALUATION")
    if experiment == "joint_selection":
        protocol = json.loads(Path(__file__).with_name("joint_selection_protocol.json").read_text())
        provenance = {field: spec[field] for field in (*REQUIRED_TEXT, *OPTIONAL_TEXT) if field in spec}
        if (
            spec["variant_id"] != protocol["base_variant"]
            or spec["relation_to_original"] != "original_definition"
            or spec["task_id"] not in {task for tasks in protocol["tasks_by_runner"].values() for task in tasks}
            or kind != "regression" or panels != {"baseline": ["age", "sex", "bmi"]}
            or cats != ["sex"]
        ):
            return {**provenance, "status": "not_applicable", "reason": "outside_frozen_joint_selection_protocol"}
        counts, cohorts, source, namespace = prepare(frame, spec, panels, cats, dates, carry)
        return {
            **provenance,
            "variant_id": spec["variant_id"] + "__joint_selection",
            "primary_metric": metric,
            "panel_columns": panels,
            "split_source": source,
            "split_namespace": namespace,
            "cohort_counts": counts,
            **evaluate_joint_selection(
                cohorts, panels["baseline"], cats, seed=seed, draws=draws, preflight=preflight,
                threads=threads, protocol=protocol,
            ),
        }

    optional = None
    routing = experiment == "availability_routing"
    if experiment in ("observed_availability", "availability_routing"):
        suffix = "__availability_routing" if routing else "__availability"
        optional = "history" if dates else "measurement"
        if optional not in panels or set(panels[optional]).difference(panels["baseline"]).intersection(cats):
            return {
                **{field: spec[field] for field in REQUIRED_TEXT},
                "variant_id": spec["variant_id"] + suffix,
                "status": "not_applicable",
                "reason": "requires_optional_numeric_history_or_measurement_block",
            }
        panels = {name: panels[name] for name in ("baseline", optional)}
        cats = [name for name in cats if name in panels[optional]]
    counts, cohorts, source, namespace = prepare(frame, spec, panels, cats, dates, carry, optional_panel=optional)
    use_history_mask = experiment == "history_mask"
    use_half_stability = experiment == "half_stability"
    use_age_composition = experiment == "age_composition"
    use_fusion = experiment == "fusion"
    train, val, test = (cohorts[part] for part in SPLITS)
    half = half_sample(train, kind, seed) if not optional and len(train) else train
    problem = eligibility_problem(cohorts, half, kind, bounds, min_class)
    result = {field: spec[field] for field in REQUIRED_TEXT}
    result.update({field: spec[field] for field in OPTIONAL_TEXT if field in spec})
    result.update({
        "primary_metric": metric,
        "panel_columns": panels,
        "split_source": source,
        "split_namespace": namespace,
        "prior_exposure": spec.get("prior_exposure", "not established; independence not inferred"),
        "cohort_counts": counts,
        "train_counts": {"full": len(train)} if optional else {"full": len(train), "half": len(half)},
        "minimum_n": bounds,
        "minimum_class_n": min_class if kind != "regression" else None,
        "half_sample_seed": seed,
        "history_order": "strictly before target" if dates else "not applicable",
    })
    if optional:
        result["variant_id"] += suffix
        result["optional_panel"] = optional
        if problem is None and any(min(c["optional_present"], c["optional_unavailable"]) < 20 for c in counts.values()):
            problem = "fewer_than_20_participants_with_either_availability_state_in_a_split"
        if routing and problem is None:
            for state in (0, 1):
                stratum = {role: part.loc[part[AVAILABILITY].eq(state)] for role, part in cohorts.items()}
                reason = eligibility_problem(stratum, stratum["train"], kind, bounds, min_class)
                if kind != "regression" and set(stratum["train"]["target"]) != set(train["target"]):
                    reason = "class_absent_from_availability_stratum"
                if reason is not None:
                    problem = f"availability_state_{state}:{reason.replace('half_training', 'training')}"
                    break
    if use_history_mask:
        result["variant_id"] += "__history_mask"
        if not dates or set(spec["history"]["features"]).intersection(cats):
            return {**result, "status": "not_applicable", "reason": "numeric_dated_history_required"}
    if use_half_stability:
        result["variant_id"] += "__half_stability"
        if (spec["task_id"], spec["variant_id"]) not in HALF_STABILITY_TARGETS:
            return {**result, "status": "not_applicable", "reason": "outside_selected_posthoc_diagnostics"}
    composition_metadata = {}
    if use_age_composition:
        result["variant_id"] += "__age_composition"
        if dates or "age" not in panels["baseline"] or "age" in cats:
            return {**result, "status": "not_applicable", "reason": "numeric_age_required_without_history"}
        if problem is None:
            samples, median_age = age_composition_samples(train, seed)
            for sample in samples.values():
                problem = eligibility_problem(cohorts, sample, kind, bounds, min_class)
                if problem is not None:
                    break
            composition_metadata = {
                "sample_sizes": {name: len(sample) for name, sample in samples.items()},
                "sample_median_ages": {name: float(sample["age"].median()) for name, sample in samples.items()},
                "minimum_age_in_older_pool": median_age,
                "sample_seed": seed + 713,
                "scope": "one draw per pool; age restriction can also shift target and other covariates",
            }
    if use_fusion:
        result["variant_id"] += "__fusion"
        if dates or "measurement" not in panels or metric not in {"r2", "roc_auc"}:
            return {**result, "status": "not_applicable", "reason": "two_modalities_and_continuous_scores_required"}
    if problem is not None:
        return {**result, "status": "insufficient_support", "reason": problem}
    if preflight:
        return {**result, "status": "preflight_ready"}

    predictions, settings = {}, {}
    mask_metadata = {}
    availability_metadata = {}
    stability_metadata = {}
    fusion_metadata = {}
    with threadpool_limits(limits=threads):
        if routing:
            scores, contrasts, settings, completed, availability_metadata = availability_routing(
                cohorts, panels["baseline"], panels[optional], cats, kind, metric, draws, seed, margin,
            )
        elif optional:
            scores, contrasts, settings, completed, availability_metadata = availability_experiment(
                cohorts, panels["baseline"], panels[optional], cats, kind, metric, draws, seed, margin,
            )
        elif use_history_mask:
            scores, contrasts, settings, completed, mask_metadata = history_mask_experiment(
                cohorts, panels["history"], spec["history"]["features"], cats, kind, metric,
                draws, seed, margin,
            )
        elif use_half_stability:
            scores, contrasts, settings, completed, stability_metadata = half_stability_experiment(
                cohorts, panels["baseline"], cats, kind, metric, draws, seed, margin,
            )
        elif use_age_composition:
            scores, contrasts, settings, completed = age_composition_experiment(
                samples, val, test, panels["baseline"], cats, kind, metric, draws, seed, margin,
            )
        elif use_fusion:
            scores, contrasts, settings, completed, fusion_metadata = fusion_experiment(
                train, val, test, panels, cats, kind, metric, draws, seed, margin,
            )
        else:
            for panel, fields in panels.items():
                for size, cohort in (("full", train), ("half", half)):
                    for family in LEARNERS:
                        key = arm_key(panel, size, family)
                        predictions[key], settings[key] = fit_arm(
                            cohort, val, test, fields, cats, kind, family, metric, seed,
                        )
            if carry is not None:
                predictions["carry"] = test[carry].to_numpy()
            y = test["target"].to_numpy()
            scores, contrasts, completed = assess(
                y, predictions, make_contrasts(panels, carry), metric, draws, seed + 100, margin,
            )
    return {
        **result,
        "status": "scored",
        "sklearn_version": sklearn_version,
        "model_seed": seed,
        "bootstrap_seed": seed + 100,
        "selected_models": settings,
        "scores": scores,
        "paired_contrasts": contrasts,
        "bootstrap_unit": "matched test participants; fixed fitted models",
        "bootstrap_strata": "class" if kind != "regression" else None,
        "requested_draws": draws,
        "valid_draws": completed,
        "equivalence_margin": margin,
        "multiplicity": "pointwise only; no across-task or selection correction",
        **({"history_mask": mask_metadata} if use_history_mask else {}),
        **({"availability": availability_metadata} if optional else {}),
        **({"half_stability": stability_metadata} if use_half_stability else {}),
        **({"age_composition": composition_metadata} if use_age_composition else {}),
        **({"fusion": fusion_metadata} if use_fusion else {}),
    }
