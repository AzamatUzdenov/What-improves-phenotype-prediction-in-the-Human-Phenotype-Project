"""Compare WatchPAT ablation and test-time masking on the same HPP participants."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from evaluation import assess
from hpp.outcomes import (
    BASE,
    CURRENT,
    MIGRAINE,
    MIGRAINE_FIELD,
    MIGRAINE_LABELS,
    PERSON,
    ROOT,
    SLEEP,
    baseline_sleep,
    legacy_modules,
    migraine_labels,
    spec_for,
    v1_categorical,
    v1_demographics,
    watched,
)
from hpp.provenance import receipt_payload
from methods.cohorts import normalize_spec, prepare

SEED = 20261202
DRAWS = 4000
MARGIN = 0.02
TASK = "migraine_status"
VARIANT = "frozen_v1_2_migraine_sleep"
SLEEP_MODEL_SHA = "a0a1e927f9f20247635b7b50193ce1fe820cddeede3d5d32de476e2cd1c0b14a"
CONTRASTS = {
    "test_hide_minus_show": {"ordinary_hidden": 1, "ordinary_available": -1},
    "full_minus_demographics": {"ordinary_available": 1, "demographics_only": -1},
    "hidden_minus_demographics": {"ordinary_hidden": 1, "demographics_only": -1},
    "masked_training_at_hidden_test": {"masked_hidden": 1, "ordinary_hidden": -1},
    "masked_training_at_available_test": {"masked_available": 1, "ordinary_available": -1},
    "train_by_test_mask": {
        "masked_hidden": 1, "ordinary_hidden": -1,
        "masked_available": -1, "ordinary_available": 1,
    },
}


class StudyError(ValueError):
    """A safe error raised by the runner's own source checks."""


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_model(pilot_dir):
    path = pilot_dir / "sleep_mask.py"
    if fingerprint(path) != SLEEP_MODEL_SHA:
        raise StudyError("The historical mask evaluator fingerprint differs from the pilot.")
    spec = spec_from_file_location("reviewed_sleep_missingness", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preflight(reference_path, pilot_dir):
    reference = receipt_payload(reference_path, Path("outcomes_score.receipt.json"), "outcomes_score")
    reference_row = next(row for row in reference["tasks"] if row["variant_id"] == VARIANT)
    qt, _, _ = legacy_modules(pilot_dir)
    fingerprints, snapshots = {}, {}
    paths = {name: watched(ROOT / path, qt, fingerprints, snapshots) for name, path in CURRENT.items()}
    label_path = watched(ROOT / MIGRAINE, qt, fingerprints, snapshots)
    expected = {path: reference["sources"][path] for path in fingerprints}
    if fingerprints != expected:
        raise StudyError("Source fingerprints differ from the outcomes run.")

    demo, _ = v1_demographics(paths, qt)
    labels = v1_categorical(migraine_labels(label_path, qt), MIGRAINE_FIELD, MIGRAINE_LABELS, set(), qt)
    table = labels.merge(demo, on=PERSON, how="left", validate="one_to_one")
    table = table.loc[table["anchor"].notna()].merge(
        baseline_sleep(paths["sleep"], demo, qt), on=PERSON, how="left", validate="one_to_one",
    )
    spec = spec_for(
        TASK, VARIANT, reference_row["target_definition"], str(label_path),
        reference_row["prediction_horizon"], relation="variant", base=BASE, added=SLEEP,
        time_policy=reference_row["feature_time_policy"],
    )
    spec["kind"] = "binary"
    _, metric, panels, cats, times, carry = normalize_spec(spec)
    counts, cohorts, _, namespace = prepare(table, spec, panels, cats, times, carry)
    if (counts != reference_row["cohort_counts"] or namespace != reference_row["split_namespace"]
            or panels != reference_row["panel_columns"] or metric != "roc_auc"):
        raise StudyError("Matched cohorts, split, metric or panels differ from the outcomes run.")
    report = {
        "status": "preflight_ready",
        "task_id": TASK,
        "variant_id": VARIANT + "_sleep_mask",
        "aggregate_only": True,
        "relation_to_original": "variant",
        "prediction_horizon": reference_row["prediction_horizon"],
        "source_release": reference_row["source_release"],
        "source_fingerprints": fingerprints,
        "feature_time_policy": reference_row["feature_time_policy"],
        "split_namespace": namespace,
        "prior_exposure": "Previously scored on this HPP split; exploratory, no independent confirmation.",
        "reference_sha256": fingerprint(reference_path),
        "runner_sha256": fingerprint(Path(__file__)),
        "historical_model_sha256": SLEEP_MODEL_SHA,
        "cohort_counts": counts,
        "panel_columns": panels,
        "seed": SEED,
        "requested_draws": DRAWS,
    }
    return report, cohorts, snapshots


def score(cohorts, historical):
    train, test = cohorts["train"], cohorts["test"]
    empty_train_mask = np.zeros(len(train), dtype=bool)
    empty_test_mask = np.zeros(len(test), dtype=bool)
    mask_seed, bootstrap_seed = np.random.SeedSequence(SEED).spawn(2)
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        demographic = historical.make_model(TASK, [])
        demographic.fit(historical.inputs(train, [], empty_train_mask), train["target"])
        demographic_score = demographic.predict_proba(historical.inputs(test, [], empty_test_mask))[:, 1]
        sleep_scores, masked_train_n = historical.predict_arms(
            train, test, TASK, list(SLEEP), np.random.default_rng(mask_seed),
        )
    predictions = {"demographics_only": demographic_score}
    predictions.update(zip(historical.ARMS, sleep_scores.T))
    scores, contrasts, completed = assess(
        test["target"].to_numpy(), predictions, CONTRASTS, "roc_auc", DRAWS, bootstrap_seed, MARGIN,
    )
    return {
        "status": "scored",
        "scores": scores,
        "paired_contrasts": contrasts,
        "primary_contrast": "test_hide_minus_show",
        "bootstrap": "Class-stratified paired test participants, fitted models fixed; pointwise intervals.",
        "valid_draws": completed,
        "fit": "Fixed C=1 logistic models; frozen covariates; validation unused.",
        "train_masked_n": masked_train_n,
        "sleep_mask": "All test participants in hidden arms. The training-mask fit hides half the training rows. "
                      "Model-specific sleep medians, scales and categorical encoding are learned only in training.",
        "min_effect_roc_auc": MARGIN,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "score"), default="preflight")
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path, help="Exact outcomes aggregate.")
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized laboratory SGE compute node.")
    if args.mode == "score" and args.preflight_receipt is None:
        parser.error("Scoring requires a verified separate preflight receipt.")
    if args.output.exists():
        parser.error("Use a fresh output path.")
    os.umask(0o077)
    try:
        model = historical_model(args.pilot_dir)
        result, cohorts, snapshots = preflight(args.reference, args.pilot_dir)
        if args.mode == "score":
            receipt = json.loads(args.preflight_receipt.read_text(encoding="utf-8"))
            if result != receipt:
                raise StudyError("Preflight does not match this run's inputs.")
            result.update(score(cohorts, model))
        for path, old in snapshots.items():
            current = path.stat()
            if old != (current.st_size, current.st_mtime_ns, current.st_dev, current.st_ino):
                raise StudyError("A fingerprinted source changed during the run.")
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except StudyError as error:
        parser.error(str(error))
    except Exception as error:
        parser.error(f"Migraine mask run stopped ({type(error).__name__}); no person-level output.")


if __name__ == "__main__":
    main()
