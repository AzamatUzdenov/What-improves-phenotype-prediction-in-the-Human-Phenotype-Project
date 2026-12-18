"""Score PhenoBench comparison 6 on an authorized lab compute node.

Use a canonical participant-level evaluation table with the original split,
target and time-eligible WatchPAT fields. Pass the reviewed WatchPAT field
list explicitly. The lab-side adapter is responsible for verifying feature
provenance, timing and the canonical split before this evaluator is run.
This evaluator writes aggregate scores, coverage and paired intervals only.
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TASKS = ("sbp", "migraine_status")
SPLITS = ("train", "validation", "test")
BASE = ["age", "sex", "bmi"]
SLEEP_FLAG = "sleep_available"
ARMS = ("ordinary_available", "ordinary_hidden", "masked_available", "masked_hidden")
CONTRASTS = {
    "sleep_loss_ordinary": (1, -1, 0, 0),
    "sleep_loss_masked": (0, 0, 1, -1),
    "mask_training_gain_available": (-1, 0, 1, 0),
    "mask_training_gain_hidden": (0, -1, 0, 1),
    "interaction_gain_hidden_minus_available": (1, -1, -1, 1),
}
BOOTSTRAP_DRAWS = 2000


class InputContractError(ValueError):
    pass


def prepare(path, task, fields):
    columns = ["participant_id", "split", "target"] + BASE
    if len(fields) != len(set(fields)) or set(fields).intersection(columns + [SLEEP_FLAG]):
        raise InputContractError("Pass distinct WatchPAT fields outside reserved columns.")
    try:
        frame = pd.read_parquet(path, columns=columns + fields)
    except (KeyError, OSError, TypeError, ValueError):
        raise InputContractError("Cannot read required columns from the evaluation table.") from None

    if frame["participant_id"].isna().any() or frame["participant_id"].duplicated().any():
        raise InputContractError("Expected one row per participant with a non-null identifier.")
    if not frame["split"].isin(SPLITS).all():
        raise InputContractError("Expected original train, validation or test split labels.")
    numeric = ["target", "age", "bmi"] + fields
    if not all(pd.api.types.is_numeric_dtype(frame[field]) for field in numeric):
        raise InputContractError("Outcome, age, BMI and WatchPAT columns must be numeric.")
    frame[numeric] = frame[numeric].astype(float)
    labeled = frame["target"].notna()
    targets = frame.loc[labeled, "target"]
    valid_target = targets.between(60, 300) if task == "sbp" else targets.isin([0, 1])
    if not valid_target.all():
        raise InputContractError("Observed outcomes violate the declared task range.")

    base = np.isfinite(frame[["age", "bmi"]]).all(axis=1) & frame["sex"].notna()
    common = labeled & base & np.isfinite(frame[fields]).all(axis=1)
    counts = {}
    for split in SPLITS:
        group = frame["split"].eq(split)
        eligible_n = int((group & labeled).sum())
        base_n = int((group & labeled & base).sum())
        common_n = int((group & common).sum())
        summary = {
            "target_eligible_n": eligible_n,
            "base_available_n": base_n,
            "common_base_and_sleep_n": common_n,
            "common_fraction_of_target_eligible": common_n / eligible_n if eligible_n else None,
        }
        if task == "migraine_status":
            common_targets = frame.loc[group & common, "target"]
            summary["common_positives"] = int(common_targets.eq(1).sum())
            summary["common_negatives"] = int(common_targets.eq(0).sum())
        counts[split] = summary

    complete = frame.loc[common].sort_values("participant_id")
    train = complete.loc[complete["split"].eq("train")]
    test = complete.loc[complete["split"].eq("test")]
    if train["target"].nunique() < 2 or test["target"].nunique() < 2:
        raise InputContractError("Train and test require outcome variation on the common cohort.")
    return train, test, counts


def inputs(frame, fields, hidden):
    values = frame[BASE + fields].copy()
    values["sex"] = values["sex"].astype(str)
    values.loc[hidden, fields] = np.nan
    values[SLEEP_FLAG] = (~hidden).astype(float)
    return values


def make_model(task, fields):
    transform = ColumnTransformer(
        [
            ("demographics", StandardScaler(), ["age", "bmi"]),
            ("sex", OneHotEncoder(handle_unknown="ignore"), ["sex"]),
            ("sleep", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), fields),
            ("available", "passthrough", [SLEEP_FLAG]),
        ],
        sparse_threshold=0,
    )
    estimator = Ridge(alpha=1.0) if task == "sbp" else LogisticRegression(C=1.0, max_iter=1000)
    return make_pipeline(transform, estimator)


def predict_arms(train, test, task, fields, rng):
    keep_train = np.zeros(len(train), dtype=bool)
    hide_train = keep_train.copy()
    hide_train[rng.permutation(len(train))[:len(train) // 2]] = True
    test_mask = np.zeros(len(test), dtype=bool)
    available = inputs(test, fields, test_mask)
    hidden = inputs(test, fields, ~test_mask)
    predictions = []
    for mask in (keep_train, hide_train):
        model = make_model(task, fields)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(inputs(train, fields, mask), train["target"])
            for features in (available, hidden):
                if task == "sbp":
                    predictions.append(model.predict(features))
                else:
                    predictions.append(model.predict_proba(features)[:, 1])
        except (ConvergenceWarning, TypeError, ValueError):
            raise InputContractError("Model fit or prediction failed on the common cohort.") from None
    return np.column_stack(predictions), int(hide_train.sum())


def paired_results(task, target, predictions, rng):
    metric = r2_score if task == "sbp" else roc_auc_score
    scores = np.array([metric(target, prediction) for prediction in predictions.T])
    weights = np.array(list(CONTRASTS.values()))
    estimates = weights @ scores
    draws = []
    if task == "migraine_status":
        strata = [np.flatnonzero(target == label) for label in (0, 1)]
    else:
        strata = [np.arange(len(target))]
    for _ in range(BOOTSTRAP_DRAWS):
        sample = np.concatenate([rng.choice(rows, size=len(rows), replace=True) for rows in strata])
        sampled_target = target[sample]
        if sampled_target.min() == sampled_target.max():
            continue
        paired_scores = [metric(sampled_target, prediction[sample]) for prediction in predictions.T]
        draws.append(weights @ paired_scores)
    if not draws:
        raise InputContractError("The paired bootstrap has no usable draws.")
    intervals = np.quantile(draws, [0.025, 0.975], axis=0).T.tolist()
    contrasts = {
        name: {"delta": float(estimate), "ci95": interval}
        for name, estimate, interval in zip(CONTRASTS, estimates, intervals)
    }
    return dict(zip(ARMS, scores.tolist())), contrasts, len(draws)


def evaluate(args):
    train, test, coverage = prepare(args.input, args.task, args.sleep_fields)
    mask_seed, bootstrap_seed = np.random.SeedSequence(args.seed).spawn(2)
    predictions, masked_n = predict_arms(
        train, test, args.task, args.sleep_fields, np.random.default_rng(mask_seed)
    )
    scores, contrasts, valid_draws = paired_results(
        args.task, test["target"].to_numpy(), predictions, np.random.default_rng(bootstrap_seed)
    )
    return {
        "task": args.task,
        "metric": "r2" if args.task == "sbp" else "roc_auc",
        "seed": args.seed,
        "sleep_fields": args.sleep_fields,
        "train_sleep_masked_n": {"ordinary": 0, "masked": masked_n},
        "coverage": coverage,
        "scores": scores,
        "paired_contrasts": contrasts,
        "valid_bootstrap_draws": valid_draws,
        "bootstrap_scope": "test participants; fitted models held fixed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--input", type=Path, required=True, help="Canonical lab-only Parquet table.")
    parser.add_argument("--output", type=Path, required=True, help="New lab-only aggregate JSON file.")
    parser.add_argument("--sleep-fields", nargs="+", required=True, help="Reviewed numeric WatchPAT columns.")
    parser.add_argument("--seed", type=int, required=True, help="Pre-specified non-negative seed.")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative.")
    if args.output.exists():
        parser.error("Output already exists. Use a new run path.")
    try:
        payload = json.dumps(evaluate(args), indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except InputContractError as exc:
        parser.error(str(exc))
    except FileExistsError:
        parser.error("Output already exists. Use a new run path.")


if __name__ == "__main__":
    main()
