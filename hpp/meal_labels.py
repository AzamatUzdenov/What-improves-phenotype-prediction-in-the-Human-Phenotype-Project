"""Fixed lab-only PPGR comparison of training-label rule and meal composition."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import hpp.meal_glucose as meal

TASK = "meal_ppgr"
VARIANT = "posix_10k_ppgr_training_label_by_meal_nutrition"
PROTOCOL = "ppgr-label-nutrition-v1"
DRAWS = 4000
MARGIN = 0.02
ALPHAS = (.01, .1, 1., 10., 100., 1000.)
MIN_PEOPLE = {"train": 30, "validation": 20, "test": 30}
POS, POS_MEAL = "positive/cgm", "positive/cgm_plus_nutrition"
SIG, SIG_MEAL = "signed_floor/cgm", "signed_floor/cgm_plus_nutrition"
CONTRASTS = {
    "label_rule:floor_signed_minus_positive/cgm": {SIG: 1, POS: -1},
    "label_rule:floor_signed_minus_positive/cgm_plus_nutrition": {SIG_MEAL: 1, POS_MEAL: -1},
    "nutrition:with_minus_without/positive": {POS_MEAL: 1, POS: -1},
    "nutrition:with_minus_without/signed_floor": {SIG_MEAL: 1, SIG: -1},
    "label_rule:by_nutrition": {SIG_MEAL: 1, SIG: -1, POS_MEAL: -1, POS: 1},
}
LABELS = {
    "positive": "Integral of the positive piecewise-linear excursion",
    "signed_floor": "Maximum of zero and the signed trapezoidal excursion integral",
}


def audited_aggregate(path, receipt, mode, stage_hash=None):
    proof = json.loads(receipt.read_text())
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if (proof.get("job_id") != os.environ["JOB_ID"] or proof.get("execution") != "weizmann_sge" or proof.get("mode") != mode
            or proof.get("output_name") != path.name or proof.get("output_sha256") != sha
            or (stage_hash is not None and proof.get("staged_code_manifest_sha256") != stage_hash)):
        raise ValueError("The required aggregate does not match its SGE receipt.")
    result = json.loads(raw)
    if result.get("aggregate_only") is not True:
        raise ValueError("The reference is not an approved aggregate.")
    return result, sha


def signed_floor(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 9 or not np.isfinite(points).all():
        raise ValueError("Both rules require nine finite event-grid readings.")
    incremental = points - points[:, [0]]
    signed_integral = 15 * (incremental[:, 1:-1].sum(axis=1)
                            + 0.5 * (incremental[:, 0] + incremental[:, -1]))
    return np.maximum(0.0, signed_integral)


def establish_arrays(records):
    if not records:
        raise ValueError("The historical event roster is empty.")
    ids, parts, history, nutrients, curves, positive = zip(*records)
    people = np.asarray(ids)
    roles = np.asarray(parts)
    groups = {name: roles == name for name in MIN_PEOPLE}
    positive = np.asarray(positive, dtype=float)
    alternate = signed_floor(curves)
    if (not np.isfinite(positive).all() or (positive < 0).any()
            or (alternate > positive + 1e-8).any() or len(roles) != sum(mask.sum() for mask in groups.values())):
        raise ValueError("The label or split is outside the fixed PPGR design.")
    totals = {}
    for role, mask in groups.items():
        difference = (positive - alternate)[mask]
        totals[role] = {
            "people": int(len(np.unique(people[mask]))),
            "meals": int(mask.sum()),
            "positive_label_zero_meals": meal.suppressed((positive[mask] == 0).sum()),
            "signed_floor_label_zero_meals": meal.suppressed((alternate[mask] == 0).sum()),
            "absolute_difference_above_1e_8_meals": meal.suppressed((difference > 1e-8).sum()),
            "median_positive_minus_signed_floor": float(np.median(difference)) if len(difference) else None,
        }
    history, nutrients = np.asarray(history), np.asarray(nutrients)
    if history.shape != (len(people), 8) or nutrients.shape != (len(people), len(meal.NUTRITION)):
        raise ValueError("Every arm requires the historical fixed feature support.")
    digest = hashlib.sha256(np.stack((positive, alternate)).astype("<f8", copy=False).tobytes()).hexdigest()
    return people, groups, history, nutrients, positive, alternate, totals, digest


def fit_predictions(groups, history, nutrients, positive, alternate):
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    train, val, test = (groups[role] for role in ("train", "validation", "test"))
    features = {"cgm": history, "cgm_plus_nutrition": np.column_stack([history, np.log1p(nutrients)])}
    predictions, selections = {}, {}
    with threadpool_limits(limits=1):
        for label, target in (("positive", positive), ("signed_floor", alternate)):
            for block, panel in features.items():
                candidates = []
                for alpha in ALPHAS:
                    ridge = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                    ridge.fit(panel[train], target[train])
                    value = r2_score(positive[val], ridge.predict(panel[val]))
                    candidates.append((value, alpha, ridge))
                value, alpha, best = max(candidates, key=lambda row: row[:2])
                arm = f"{label}/{block}"
                predictions[arm] = best.predict(panel[test])
                selections[arm] = {"ridge_alpha": alpha, "positive_validation_r2": value}
    return predictions, selections


def task_result(people, test, target, predictions, selections, totals, label):
    secondary = label == "signed_floor"
    result = meal.paired_metrics(people[test], target[test], predictions, DRAWS, contrasts=CONTRASTS)
    row = {
        "task_id": TASK,
        "variant_id": VARIANT + ("__signed_floor_test" if secondary else ""),
        "status": result["status"],
        "relation_to_original": "variant",
        "primary_metric": "r2",
        "target_definition": LABELS[label] + " relative to interpolated glucose at meal onset",
        "prediction_horizon": "0-120 min after logged meal",
        "source_route": f"{meal.DIET} + {meal.CGM} + {meal.BULK}",
        "split_namespace": meal.SPLIT_NAMESPACE,
        "target_unit": "mg/dL*min",
        "training_labels": {"reference": "positive", "alternative": "signed_floor"},
        "validation_label": "positive",
        "test_label": label,
        "secondary": secondary,
        "cohort_counts": {role: {"common": values["people"], "meals": values["meals"]}
                          for role, values in totals.items()},
        "equivalence_margin": MARGIN,
        "requested_draws": DRAWS,
        "bootstrap_unit": "test participants with all their meals; fixed fits",
        "selected_models": selections,
    }
    if result["status"] == "scored":
        row["scores"] = result["scores"]
        row["valid_participant_bootstrap_draws"] = result["valid_participant_bootstrap_draws"]
        row["paired_contrasts"] = {}
        for name, contrast in result["paired_contrasts"].items():
            lo, hi = contrast["r2"]["paired_interval_99"]
            row["paired_contrasts"][name] = {
                "delta": contrast["r2"]["delta"], "ci99_pointwise": [lo, hi], "weights": CONTRASTS[name],
                "within_equivalence_margin": -MARGIN <= lo <= hi <= MARGIN,
            }
    return row


def run(source, baseline, baseline_sha, frozen, eligibility_sha):
    def evaluate(records, draws, *, history_design=False):
        if history_design or draws != DRAWS:
            raise ValueError("Use the fixed eight-point event roster with the locked bootstrap count.")
        people, groups, history, nutrients, positive, alternate, totals, digest = establish_arrays(records)
        snapshot = {
            "contract": PROTOCOL,
            "historical_meal_preflight_sha256": baseline_sha,
            **{key: baseline["snapshot"][key] for key in ("source_sha256", "read_bulk_evidence_sha256",
                                                         "matched_event_roster_sha256", "matched_split")},
            "matched_label_values_sha256": digest,
        }
        report = {"snapshot": snapshot, "label_audit": totals, "tasks": []}
        for part, details in snapshot["matched_split"].items():
            if any(totals[part][field] != details[field] for field in ("people", "meals")):
                raise ValueError("Cohort counts differ from the historical event roster.")
        if frozen is not None and (frozen.get("task_id") != TASK or frozen.get("status") != "preflight_ready"
                                   or frozen.get("snapshot") != snapshot):
            raise ValueError("The paired exposure and both label values must match the locked stage.")
        if any(totals[role]["people"] < minimum for role, minimum in MIN_PEOPLE.items()):
            return {**report, "status": "insufficient_support"}
        if np.unique(positive[groups["validation"]]).size < 2:
            return {**report, "status": "constant_validation_label"}
        if frozen is None:
            return {**report, "status": "preflight_ready"}
        predictions, selections = fit_predictions(groups, history, nutrients, positive, alternate)
        test = groups["test"]
        rows = [task_result(people, test, values, predictions, selections, totals, name)
                for name, values in (("positive", positive), ("signed_floor", alternate))]
        return {**report, "status": "scored" if rows[0]["status"] == "scored" else "insufficient_score_support",
                "tasks": rows, "eligibility_sha256": eligibility_sha}

    # The existing entry point rebuilds and verifies the historical roster
    # before handing protected records to its evaluator. Only that evaluator
    # is replaced inside this process, leaving the underlying data rules intact.
    with patch.object(meal, "evaluate", new=evaluate):
        result = meal.run(source, receipt=baseline, draws=DRAWS)
    result.pop("task_ids")
    return {
        **result,
        "task_id": TASK, "variant_id": VARIANT, "relation_to_original": "variant",
        "mode": "eligibility" if frozen is None else "score",
        "target": {"labels": LABELS, "unit": "mg/dL*min", "reference": "interpolated meal-onset glucose"},
        "scope": "Frozen POSIX discovery event roster. Change only the training-label arithmetic and presence "
                 "of the four already observed meal nutrients. No S17 equivalence is established.",
        "design": {
            "grid_minutes": list(range(0, 121, 15)), "center": "interpolated glucose at logged meal onset",
            "units": "mg/dL*min", "labels": LABELS, "validation_label": "positive",
            "primary_test_label": "positive", "secondary_test_label": "signed_floor without refitting",
            "inputs": "Eight strictly prior native readings; added log1p kcal, carbs, protein and lipid",
            "food_input_columns": meal.NUTRITION, "learner": "Ridge", "ridge_grid": ALPHAS,
            "participant_split": meal.SPLIT_NAMESPACE, "minimum_participants": MIN_PEOPLE,
            "bootstrap_draws": DRAWS, "practical_r2_margin": MARGIN,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=Path(os.environ["HPP_ROOT"]))
    parser.add_argument("--historical-eligibility", type=Path, required=True)
    parser.add_argument("--historical-receipt", type=Path, required=True)
    parser.add_argument("--eligibility-job", default=None)
    parser.add_argument("--expected-stage-hash")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("JOB_ID") or args.output.exists():
        parser.error("Use a granted SGE job and a fresh aggregate path.")
    try:
        historical, base_sha = audited_aggregate(args.historical_eligibility, args.historical_receipt, "meal_preflight")
        if historical.get("snapshot", {}).get("contract") != meal.SNAPSHOT_VERSION:
            raise ValueError("The historical receipt mismatch prevents any model fit.")
        frozen, digest = None, None
        if args.eligibility_job is not None:
            if args.eligibility_job != os.environ["JOB_ID"] or not args.expected_stage_hash:
                raise ValueError("Scoring requires the locked eligibility job and this code stage.")
            prefix = "ppgr_label_eligibility"
            frozen, digest = audited_aggregate(Path(prefix + ".aggregate.json"), Path(prefix + ".receipt.json"),
                                              "ppgr_label_eligibility", args.expected_stage_hash)
        result = run(args.pheno_root, historical, base_sha, frozen, digest)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError, OverflowError, ImportError, AttributeError) as error:
        parser.error(f"The protected PPGR label matrix failed ({type(error).__name__}).")


if __name__ == "__main__":
    main()
