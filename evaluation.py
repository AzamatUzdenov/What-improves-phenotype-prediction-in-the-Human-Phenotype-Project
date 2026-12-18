"""Score matched predictions and form paired participant bootstrap intervals."""


import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from methods.cohorts import LEARNERS, SIZES


def metric_values(target, preds, metric):
    if metric == "r2":
        return 1 - np.square(preds - target[:, None]).sum(axis=0) / np.square(target - target.mean()).sum()
    if metric == "roc_auc":
        return np.array([roc_auc_score(target, column) for column in preds.T])
    return np.array([balanced_accuracy_score(target, column) for column in preds.T])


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
