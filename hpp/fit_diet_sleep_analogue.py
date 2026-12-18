"""Fit and compare two cross-fitted nuisance policies for the lab diet/sleep analogue."""

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from hpp.score_diet_sleep_causal_effect import (
    COMPARISON,
    REFERENCE,
    STRICT,
    TASK,
    asmd,
    cluster_summary,
    count_small,
    distribution,
    hajek,
    require,
    support,
)

FOLDS = tuple(range(5))
MIN_OUTER_ARM = 10
MIN_COMPLETE_ARM = 50
MIN_RETAINED_ARM = 25
ALPHA = 0.05
PRIOR_HR = "s0_sleep_hr_bpm"
REQUIRED = ("participant_id", "fold", "treated", "outcome_bpm", "quality")
HGB = {
    "max_iter": 100,
    "learning_rate": 0.05,
    "max_leaf_nodes": 7,
    "min_samples_leaf": 10,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 20261202,
}
LIMITS = [
    "The comparison is conditioned on complete eligible occasions and reference-propensity overlap.",
    "The estimand weights each retained occasion equally. Intervals cluster repeated occasions by participant.",
    "Pointwise intervals condition on the fitted nuisances and selected cohort. No full-refit bootstrap is run.",
    "Prior heart rate is included in adjustment; its placebo is a balance diagnostic and does not test hidden confounding.",
    "The WatchPAT quality diagnostic is restricted by source QC. This analogue does not establish a causal effect or reproduce canonical C1.",
]


def normalize(frame, covariates):
    require(
        isinstance(covariates, (list, tuple))
        and all(isinstance(name, str) and name.strip() for name in covariates)
        and len(set(covariates)) == len(covariates)
        and {"sex", PRIOR_HR}.issubset(covariates)
        and set(REQUIRED).isdisjoint(covariates),
        "Covariates must be unique, include sex and prior HR, and exclude outcomes, QC, IDs and folds.",
    )
    fields = [*REQUIRED, *covariates]
    require(frame.columns.is_unique and set(fields).issubset(frame.columns), "Required input columns are missing or repeated.")
    rows = frame.loc[:, fields].reset_index(drop=True).copy()
    people = rows["participant_id"].astype("string").str.strip()
    sex = rows["sex"].astype("string").str.strip()
    require(people.notna().all() and people.ne("").all(), "A participant key is absent.")
    require(sex.notna().all() and sex.ne("").all(), "A required sex category is absent.")
    rows["participant_id"] = people
    rows["sex"] = sex.astype(str)
    numeric = [key for key in ("fold", "treated", "outcome_bpm", "quality", *covariates) if key != "sex"]
    rows[numeric] = rows[numeric].apply(pd.to_numeric, errors="coerce")
    require(np.isfinite(rows[numeric].to_numpy(dtype=float, na_value=np.nan)).all(), "Complete occasions need finite numerical values.")
    require(rows["fold"].isin(FOLDS).all() and rows["treated"].isin((0, 1)).all(),
            "Expected one of five folds and binary treatment.")
    require(rows.groupby("participant_id")["fold"].nunique().le(1).all(), "A participant appears in multiple outer folds.")
    require(rows["quality"].between(90, 100).all() and rows["outcome_bpm"].gt(0).all()
            and rows[PRIOR_HR].gt(0).all(), "Heart rate or WatchPAT quality is outside the analogue contract.")
    rows[["fold", "treated"]] = rows[["fold", "treated"]].astype(int)
    return rows


def arm_support(frame):
    grouped = frame.groupby("treated")["participant_id"]
    people = grouped.nunique()
    occasions = grouped.size()
    return {
        str(arm): {
            "participants": count_small(int(people.get(arm, 0))),
            "occasions": count_small(int(occasions.get(arm, 0))),
        }
        for arm in (0, 1)
    }


def enough(frame, minimum):
    counts = frame.groupby("treated")["participant_id"].nunique()
    return all(counts.get(arm, 0) >= minimum for arm in (0, 1))


def model(covariates, estimator):
    numeric = [name for name in covariates if name != "sex"]
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["sex"]),
        ],
        sparse_threshold=0,
    )
    return make_pipeline(preprocess, estimator)


def nuisances(rows, covariates):
    fits = {key: np.full((len(rows), 3), np.nan) for key in (REFERENCE, COMPARISON)}
    audit = []
    for outer in FOLDS:
        calibration = (outer + 1) % len(FOLDS)
        scoring = rows["fold"].eq(outer)
        calibrating = rows["fold"].eq(calibration)
        score, outer_train = rows.loc[scoring], rows.loc[~scoring]
        prop_train, prop_calibrate = rows.loc[~scoring & ~calibrating], rows.loc[calibrating]
        raw_hgb = model(covariates, HistGradientBoostingClassifier(**HGB))
        raw_hgb.fit(prop_train[covariates], prop_train["treated"])
        calibration_logits = raw_hgb.decision_function(prop_calibrate[covariates]).reshape(-1, 1)
        calibrator = LogisticRegression(C=1.0, max_iter=1000)
        calibrator.fit(calibration_logits, prop_calibrate["treated"])
        test_logits = raw_hgb.decision_function(score[covariates]).reshape(-1, 1)
        fits[REFERENCE][scoring, 0] = calibrator.predict_proba(test_logits)[:, 1]

        alternate = model(covariates, LogisticRegression(C=1.0, max_iter=1000))
        alternate.fit(outer_train[covariates], outer_train["treated"])
        fits[COMPARISON][scoring, 0] = alternate.predict_proba(score[covariates])[:, 1]

        for name, make_outcome in (
            (REFERENCE, lambda: HistGradientBoostingRegressor(**HGB)),
            (COMPARISON, lambda: Ridge(alpha=1.0)),
        ):
            for arm in (0, 1):
                training = outer_train.loc[outer_train["treated"].eq(arm)]
                regression = model(covariates, make_outcome())
                regression.fit(training[covariates], training["outcome_bpm"])
                fits[name][scoring, arm + 1] = regression.predict(score[covariates])
        audit.append({
            "score_fold": outer,
            "propensity_hgb_fit_folds": sorted(set(FOLDS) - {outer, calibration}),
            "propensity_hgb_calibration_fold": calibration,
            "outcome_and_alternate_propensity_fit_folds": sorted(set(FOLDS) - {outer}),
            "score_support": arm_support(score),
            "hgb_propensity_fit_support": arm_support(prop_train),
            "hgb_propensity_calibration_support": arm_support(prop_calibrate),
            "outcome_and_alternate_support": arm_support(outer_train),
        })
    return fits, audit


def cluster_intervals(values, people):
    result = cluster_summary(values, people)
    estimate, se = result["estimate"], result["cluster_se"]
    width = NormalDist().inv_cdf(0.995) * se
    return {**result, "pointwise_ci99": [estimate - width, estimate + width]}


def balance(retained, covariates, weights):
    treated = retained["treated"].to_numpy() == 1
    pairs = [(name, retained[name].to_numpy(), 0.05 if name in STRICT else 0.10)
             for name in covariates if name != "sex"]
    # These frequencies are descriptive, after OOF prediction. Model encoders
    # are independently fitted on each model's training rows.
    for i, category in enumerate(sorted(retained["sex"].unique())):
        pairs.append((f"sex_indicator_{i}", retained["sex"].eq(category).to_numpy(dtype=float), 0.05))
    fields = {}
    for name, values, threshold in pairs:
        low, high = values[~treated], values[treated]
        after = asmd(low, high, weights[~treated], weights[treated])
        fields[name] = {
            "asmd_unweighted": asmd(low, high, np.ones(len(low)), np.ones(len(high))),
            "asmd_weighted": after,
            "threshold": threshold,
            "within_threshold": after is not None and after <= threshold,
        }
    return {"fields": fields, "all_within_threshold": all(value["within_threshold"] for value in fields.values())}


def summarize_arm(rows, retained, reference_mask, predictions, covariates):
    e, mu0, mu1 = predictions[reference_mask].T
    treatment = retained["treated"].to_numpy()
    outcome = retained["outcome_bpm"].to_numpy()
    people = retained["participant_id"].tolist()
    weights = 1 / np.where(treatment == 1, e, 1 - e)
    predictions_difference = mu1 - mu0
    estimates = predictions_difference + weights * np.where(treatment == 1, outcome - mu1, mu0 - outcome)
    series = retained.rename(columns={"participant_id": "participant", "outcome_bpm": "outcome", PRIOR_HR: "prior_hr"})
    summary_rows = series[["participant", "treated", "outcome", "quality", "prior_hr"]].to_dict("records")
    arms = {}
    for arm in (0, 1):
        observed = treatment == arm
        inverse = weights[observed]
        shares = inverse / math.fsum(inverse)
        arms[str(arm)] = {
            **support([row for row in summary_rows if row["treated"] == arm]),
            "occasion_weight_ess": float(1 / np.square(shares).sum()),
            "propensity_pretrim": distribution(predictions[rows["treated"].eq(arm), 0].tolist()),
            "propensity_retained": distribution(e[observed].tolist()),
            "unclipped_weight": distribution(inverse.tolist()),
        }
    summary = {
        "aipw_bpm": cluster_intervals(estimates, people),
        "hajek_ipw_bpm": hajek(summary_rows, weights, "outcome"),
        "outcome_regression_bpm": cluster_intervals(predictions_difference, people),
        "balance": balance(retained, covariates, weights),
        "overlap_and_ess": arms,
        "within_reference_trim_but_outside_own_propensity_trim": count_small(
            int(((e < ALPHA) | (e > 1 - ALPHA)).sum())
        ),
        "reference_trim_used": True,
        "oof_propensity_brier_before_trim": float(np.square(predictions[:, 0] - rows["treated"].to_numpy()).mean()),
        "diagnostic_controls": {
            "s0_pre_treatment_hr_bpm_hajek": hajek(summary_rows, weights, "prior_hr"),
            "s1_hr_quality_range_restricted_hajek": hajek(summary_rows, weights, "quality"),
            "limitations": "Prior HR is an adjustment covariate; S1 quality was restricted at eligibility.",
        },
    }
    return summary, estimates


def evaluate_complete(frame, covariates):
    """Return only aggregate comparison over the common, reference-trimmed complete cases."""
    rows = normalize(frame, covariates)
    covariates = list(covariates)
    by_fold = {str(fold): arm_support(rows.loc[rows["fold"].eq(fold)]) for fold in FOLDS}
    cohort = {
        "complete_d1_s1": {
            "participants": count_small(rows["participant_id"].nunique()), "occasions": count_small(len(rows)),
        },
        "pretrim_treatment_arms": arm_support(rows),
        "pretrim_fold_arms": by_fold,
    }
    result = {
        "task_id": TASK,
        "matrix_arm": "analogue_nuisance_model_sensitivity",
        "input_kind": "paper_inspired_analogue",
        "analysis_scope": "complete-case observational contrast in an independently built HPP analogue",
        "adjustment_fields": covariates,
        "estimand": "Occasion-level high-minus-low adjusted sleeping heart rate in bpm on reference-trimmed complete cases.",
        "inference": "Pointwise 95% and 99% participant-cluster normal intervals for AIPW and method difference, conditional on fitted nuisances.",
        "minimum_support": {
            "complete_distinct_people_per_arm": MIN_COMPLETE_ARM,
            "outer_fold_distinct_people_per_arm": MIN_OUTER_ARM,
            "retained_distinct_people_per_arm": MIN_RETAINED_ARM,
        },
        "trim": {"kind": "common_symmetric_propensity_trim", "reference_arm": REFERENCE, "alpha": ALPHA},
        "nuisance_settings": {
            REFERENCE: {"hgb": HGB, "sigmoid_calibration_logistic_c": 1.0},
            COMPARISON: {"logistic_c": 1.0, "ridge_alpha": 1.0},
        },
        "cohort": cohort,
        "limitations": LIMITS,
        "leaderboard": False,
    }
    unsupported_folds = [fold for fold in FOLDS if not enough(rows.loc[rows["fold"].eq(fold)], MIN_OUTER_ARM)]
    if not enough(rows, MIN_COMPLETE_ARM) or unsupported_folds:
        return {**result, "status": "insufficient_support", "reason": "pretrim_treatment_arm_or_outer_fold_support",
                "unsupported_outer_folds": unsupported_folds}

    with threadpool_limits(limits=1):
        predictions, audit = nuisances(rows, covariates)
    result["fold_audit"] = audit
    reference = predictions[REFERENCE][:, 0]
    require(all(np.isfinite(values).all() for values in predictions.values()), "Out-of-fold nuisance forecasts are nonfinite.")
    mask = (reference >= ALPHA) & (reference <= 1 - ALPHA)
    retained = rows.loc[mask]
    cohort.update({
        "retained_reference_support": {
            "participants": count_small(retained["participant_id"].nunique()),
            "occasions": count_small(len(retained)),
        },
        "retained_treatment_arms": arm_support(retained),
        "retained_fold_arms": {str(fold): arm_support(retained.loc[retained["fold"].eq(fold)]) for fold in FOLDS},
        "retained_fraction_of_complete_occasions": len(retained) / len(rows),
    })
    if not enough(retained, MIN_RETAINED_ARM):
        return {**result, "status": "insufficient_support", "reason": "reference_trimmed_treatment_arm_support"}
    alternate = predictions[COMPARISON][mask, 0]
    if (alternate <= 0).any() or (alternate >= 1).any():
        return {**result, "status": "insufficient_support", "reason": "alternate_propensity_boundary_on_retained_rows"}
    summaries, estimates = {}, {}
    for name, fit in predictions.items():
        summaries[name], estimates[name] = summarize_arm(rows, retained, mask, fit, covariates)

    return {
        **result,
        "status": "scored",
        "results": summaries,
        "paired_aipw_difference_bpm": cluster_intervals(
            estimates[COMPARISON] - estimates[REFERENCE], retained["participant_id"].tolist(),
        ),
        "paired_difference_order": "logistic_ridge minus calibrated_hgb",
    }
