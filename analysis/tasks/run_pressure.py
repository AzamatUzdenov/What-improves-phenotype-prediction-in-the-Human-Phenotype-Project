"""Compare fixed budgets of seated SBP readings on authorized Weizmann SGE."""

import argparse
import hashlib
import json
import os
from pathlib import Path

DRAWS = 4000
FAMILIES = ("linear", "tabicl")
R2_MARGIN = 0.02
MAE_MARGIN = 0.5
BMI_MARGIN = 1.0
NHANES_NAMESPACE = "phenobench-sbp-reading-budget-2009-development-2011-test-v1"
FOLLOWUP_DAYS = (548, 913)


def numeric_slope(design, target, weight):
    """Fit the BMI slope by solving weighted normal equations."""
    import numpy as np

    left = design.T * weight
    return np.linalg.solve(left @ design, left @ target)[1]


def point_interval(point, draws, margin=None):
    import numpy as np

    lo, hi = (float(x) for x in np.quantile(draws, [0.005, 0.995]))
    result = {"estimate": float(point), "ci99_pointwise": [lo, hi]}
    if margin is not None:
        result.update({
            "margin": margin,
            "practical_decision": (
                "practical_positive" if lo > margin else
                "practical_negative" if hi < -margin else
                "practical_equivalence" if -margin < lo and hi < margin else "inconclusive"
            ),
        })
    return result


def slope_design(bmi, age, sex):
    import numpy as np
    import pandas as pd

    sex_indicators = pd.get_dummies(sex, drop_first=True, dtype=float).to_numpy()
    return np.column_stack((np.ones(len(bmi)), bmi / 5, age / 10, sex_indicators))


def slope_contrasts(samples, full_pair, test, *, draws, seed):
    import numpy as np

    treatment_names = list(samples)
    training = full_pair.set_index("participant_id", drop=False)
    design = slope_design(training["bmi"].to_numpy(), training["age"].to_numpy(), training["sex"])
    pair_y = training["target"].to_numpy()
    parts = [(np.arange(len(training)), pair_y)]
    for arm in samples.values():
        positions = training.index.get_indexer(arm["participant_id"])
        if (positions < 0).any():
            raise ValueError("A training allocation is outside the shared participant pool.")
        parts.append((positions, arm["target"].to_numpy()))
    test_design = slope_design(test["bmi"].to_numpy(), test["age"].to_numpy(), test["sex"])
    test_y = test["target"].to_numpy()

    def evaluate(w_train, w_test):
        values = [numeric_slope(design[ix], y, w_train[ix]) for ix, y in parts]
        return np.array(values + [numeric_slope(test_design, test_y, w_test)])

    point = evaluate(np.ones(len(training)), np.ones(len(test)))
    rng = np.random.default_rng(seed)

    def bootstrap_count(n):
        return np.bincount(rng.integers(0, n, size=n), minlength=n)

    boot = np.array([evaluate(bootstrap_count(len(training)), bootstrap_count(len(test))) for _ in range(draws)])
    names = ["training_full_pair_reference", *treatment_names, "test_full_pair"]
    arm_slopes = {name: point_interval(point[i], boot[:, i]) for i, name in enumerate(names)}
    half_mean = np.mean(point[2:-1])
    half_draw = np.mean(boot[:, 2:-1], axis=1)
    arm_slopes["mean_separate_half_pair"] = point_interval(half_mean, half_draw)
    contrasts = {
        "two_per_half_minus_one_per_full": point_interval(half_mean - point[1], half_draw - boot[:, 1], BMI_MARGIN),
        "one_per_full_minus_full_pair": point_interval(point[1] - point[0], boot[:, 1] - boot[:, 0], BMI_MARGIN),
        "two_per_half_minus_full_pair": point_interval(half_mean - point[0], half_draw - boot[:, 0], BMI_MARGIN),
    }
    return {"unit": "mmHg per 5 kg/m² higher BMI", "adjusted_for": ["age", "sex"],
            "scope": "Unweighted associations in repeat-complete examined individuals; observational.",
            "bootstrap_unit": "Paired training participants before allocation with fixed allocation membership; independent test draws.",
            "coefficients": arm_slopes, "paired_contrasts": contrasts, "draws": draws}


def predictive_contrasts(full, halves):
    effects = {
        family: {**{f"{arm}/{family}": 1 / len(halves) for arm in halves}, f"{full}/{family}": -1}
        for family in FAMILIES
    }
    interaction = dict(effects["tabicl"])
    interaction.update({name: -weight for name, weight in effects["linear"].items()})
    return {"allocation/linear": effects["linear"], "allocation/tabicl": effects["tabicl"],
            "allocation_by_method": interaction}


def paired_mae(test_y, predictions, contrasts, *, draws, seed):
    import numpy as np

    names = list(predictions)
    errors = np.abs(np.column_stack([predictions[name] for name in names]) - test_y[:, None])
    weights = np.array([[terms.get(name, 0) for terms in contrasts.values()] for name in names])
    deltas = errors @ weights
    rng = np.random.default_rng(seed)
    boot = np.array([deltas[rng.integers(0, len(deltas), size=len(deltas))].mean(axis=0) for _ in range(draws)])
    return {name: point_interval(deltas[:, i].mean(), boot[:, i], MAE_MARGIN)
            for i, name in enumerate(contrasts)}


def evaluate_budget(frame, spec, *, preflight, draws):
    import numpy as np
    from repeat_labels import (
        HALF_SEEDS,
        MINIMUM_N,
        READINGS,
        SEED,
        evaluate_repeat_labels,
    )
    from score_matrix import (
        SPLITS,
        assess,
        fit_arm,
        half_sample,
        normalize_spec,
        prepare,
        sklearn_version,
    )
    from threadpoolctl import threadpool_limits

    previous = evaluate_repeat_labels(frame, spec, preflight=True, draws=draws)
    if previous["status"] != "preflight_ready":
        return previous
    kind, metric, panels, cats, dates, carry = normalize_spec(spec)
    fields = panels["baseline"]
    _, cohorts, _, _ = prepare(frame, spec, panels, cats, dates, carry)
    train, validation, test = (cohorts[part] for part in SPLITS)
    if len(train) % 2:
        drop_at = np.random.default_rng(SEED).integers(len(train))
        train = train.drop(train.index[drop_at])
    indexed = frame.set_index(frame["participant_id"].astype("string").str.strip())
    full = "one_per_full"
    halves = [f"two_per_half_seed_{seed}" for seed in HALF_SEEDS]
    full_first = train.assign(target=train["participant_id"].map(indexed[READINGS[0]]))
    full_pair = train.assign(target=train["participant_id"].map(indexed[list(READINGS)].mean(axis=1)))
    training = {full: full_first}
    for arm, seed in zip(halves, HALF_SEEDS):
        training[arm] = half_sample(full_pair, kind, seed)

    budget = {arm: len(sample) * (1 if arm == full else 2) for arm, sample in training.items()}
    if set(budget.values()) != {len(train)} or len(test) < MINIMUM_N["test"]:
        raise ValueError("Allocation failed to preserve the number of readings or common test.")
    previous.update({
        "fixed_reading_budget": budget,
        "prespecified_families": list(FAMILIES),
        "planned_fitted_arm_scores": len(training) * len(FAMILIES),
        "planned_headline_cells": 4,
        "planned_association_fits_in_training": len(training) + 1,
        "planned_association_fit_on_test": 1,
        "practical_margins": {"r2": R2_MARGIN, "mae_mmHg": MAE_MARGIN, "bmi_slope_mmHg_per_5": BMI_MARGIN},
        "test_reference": "Arithmetic mean of the first two valid seated readings on all test participants.",
        "target_unit": "mmHg",
    })
    if preflight:
        return previous

    from tabicl_arm import fit_tabicl_arm

    predictions, metadata = {}, {}
    test_features = test[fields]
    y_test = test["target"].to_numpy()
    with threadpool_limits(limits=1):
        for arm, sample in training.items():
            predictions[f"{arm}/linear"], metadata[f"{arm}/linear"] = fit_arm(
                sample, validation, test_features, fields, cats, kind, "linear", metric, SEED)
            predictions[f"{arm}/tabicl"], metadata[f"{arm}/tabicl"] = fit_tabicl_arm(
                sample, validation, test_features, fields, cats, kind, metric, SEED)

        terms = predictive_contrasts(full, halves)
        scores, r2, completed = assess(y_test, predictions, terms, metric, draws, SEED + 100, R2_MARGIN)
        mae = paired_mae(y_test, predictions, terms, draws=draws, seed=SEED + 100)
        slopes = slope_contrasts(training, full_pair, test, draws=draws, seed=SEED + 101)

    cell_scores = {}
    for family in FAMILIES:
        baseline = scores[f"{full}/{family}"]
        summary = {metric: float(np.mean([scores[f"{arm}/{family}"][metric] for arm in halves]))
                   for metric in ("r2", "mae", "rmse")}
        cell_scores[f"{full}/{family}"] = baseline
        cell_scores[f"mean_separate_half_pair/{family}"] = summary
    return {**previous, "status": "scored", "sklearn_version": sklearn_version, "fitted_models": metadata,
            "fitted_arm_scores": scores, "headline_cells": cell_scores, "paired_r2": r2, "paired_mae": mae,
            "association": slopes, "test_bootstrap_draws": completed,
            "bootstrap_note": "Pointwise paired resampling of the common held-out participants, fixed fitted arms."}


def nhanes_input(data_dir):
    """Use the 2009–10 release for development and 2011–12 for testing."""
    import pandas as pd
    import run_nhanes_repeat_labels as previous
    from score_matrix import split_assignment

    development, dev_ids, dev_receipts, dev_counts = previous.load_cycle(data_dir, "development")
    test, test_ids, test_receipts, test_counts = previous.load_cycle(data_dir, "test")
    if dev_ids.intersection(test_ids):
        raise ValueError("Development and test NHANES releases overlap by public respondent key.")
    is_train = development["participant_id"].map(
        lambda person: split_assignment(person, NHANES_NAMESPACE)).eq("train")
    development["split"] = is_train.map({True: "train", False: "validation"})
    test["split"] = "test"
    population = pd.concat((development, test), ignore_index=True)
    frame = previous.endpoint_frame(population, "sbp")
    spec = previous.endpoint_spec("sbp")
    sources = {"source_counts": {"development": dev_counts, "test": test_counts},
               "source_receipts": {**dev_receipts, **test_receipts},
               "disjoint_cycle_keys_verified": True,
               "measurement_protocol": "Auscultatory BPX seated consecutive readings after five minutes of rest.",
               "scope": "Repeat-complete exam participants aged 40–70. Predictive and BMI results are unweighted.",
               "data_use": previous.DATA_USE}
    return frame, spec, sources


def v2_demographics(paths, qt):
    """Bind V2 BMI to the closest unambiguous V2 visit date."""
    import pandas as pd
    from run_non_cbc_matrix import PERSON, V2

    events = qt.read_pheno(paths["events"], ["research_stage_date"])
    events = events.loc[events["stage"].eq(V2)].copy()
    events["anchor"] = qt.timestamp(events["research_stage_date"])
    anchor = qt.stable_rows(events[[PERSON, "anchor"]], ["anchor"]).dropna(subset=["anchor"])
    clock = qt.pheno_collection_column(paths["bmi"], None)
    measured = qt.read_pheno(paths["bmi"], [clock, "bmi"])
    bmi = measured.loc[measured["stage"].eq(V2), [PERSON, clock, "bmi"]].copy()
    bmi["bmi_time"] = qt.timestamp(bmi.pop(clock))
    bmi["bmi"] = pd.to_numeric(bmi["bmi"], errors="coerce")
    bmi = bmi.loc[bmi["bmi"].between(10, 100) & bmi["bmi_time"].notna()].merge(
        anchor, on=PERSON, validate="many_to_one"
    )
    bmi["lag"] = (bmi["bmi_time"] - bmi["anchor"]).abs()
    bmi = bmi.loc[bmi["lag"].le(pd.Timedelta(days=30))]
    bmi = bmi.loc[bmi["lag"].eq(bmi.groupby(PERSON)["lag"].transform("min"))]
    bmi = qt.stable_rows(bmi[[PERSON, "bmi", "bmi_time"]], ["bmi", "bmi_time"])
    return anchor.merge(bmi[[PERSON, "bmi"]], on=PERSON, validate="one_to_one")


def hpp_input(pheno_root, pilot):
    import pandas as pd
    from run_non_cbc_matrix import (
        BASE,
        ENDPOINTS,
        NAMESPACE,
        PERSON,
        PHENO,
        V2,
        legacy_modules,
        spec_for,
        v1_demographics,
    )
    from run_repeat_labels import join_visit, pressure_pairs
    from score_matrix import split_assignment

    qt, _, _ = legacy_modules(pilot)
    paths = {name: pheno_root / PHENO[name] for name in ("events", "bmi", "pressure")}
    sources, snapshots = {}, {}
    for key, path in paths.items():
        sources[key], snapshots[key] = qt.source_fingerprint(path)
    demo, _ = v1_demographics(paths, qt)
    adults = demo.loc[demo["age"].between(40, 70)]
    readings = ENDPOINTS["sbp"].fields
    frame, audit = pressure_pairs(paths["pressure"], readings, adults, "sbp", qt)
    spec = spec_for(
        "sbp", "same_visit_sbp_reading_budget_tabicl",
        "Mean of the first two individually valid same-visit seated systolic readings.",
        f"{paths['pressure']}:" + ",".join(readings),
        "V1 contemporaneous recovery within repeat-complete age-40–70 participants",
        relation="original_definition", base=BASE,
        time_policy="V1 age, sex and BMI only; pressure and timestamps are withheld from predictor inputs.",
    )
    sources["pair_eligibility"] = audit
    sources["scope"] = "Discovery HPP people; previous HPP exposure is possible."
    sources["measurement_protocol"] = "Two source-labeled same-row seated readings, dated within 30 days of V1."

    followup_demo = v2_demographics(paths, qt)
    clock = audit["source_clock"]
    source = qt.read_pheno(paths["pressure"], [clock, *readings])
    followup = source.loc[source["stage"].eq(V2), [PERSON, clock, *readings]].copy()
    followup["observed"] = qt.timestamp(followup.pop(clock))
    for name in readings:
        followup[name] = pd.to_numeric(followup[name], errors="coerce")
    followup = followup.loc[
        followup["observed"].notna() & followup[readings[0]].between(60, 300) &
        followup[readings[1]].between(60, 300)
    ].drop_duplicates()
    followup = join_visit(followup, followup_demo, "observed")
    followup = followup.loc[~followup[PERSON].duplicated(keep=False)].copy()
    followup["target"] = followup[list(readings)].mean(axis=1)

    visit_columns = [PERSON, "observed", "anchor", "bmi", "target"]
    initial = frame[[*visit_columns, "age", "sex"]].dropna(subset=["bmi", "age", "sex"])
    initial = initial.loc[initial[PERSON].map(lambda key: split_assignment(key, NAMESPACE)).eq("test")]
    longitudinal = initial.merge(
        followup[visit_columns], on=PERSON, how="inner", suffixes=("_v1", "_v2"), validate="one_to_one"
    )
    gap = (longitudinal["observed_v2"] - longitudinal["observed_v1"]) / pd.Timedelta(days=1)
    longitudinal["gap_days"] = gap
    paired = longitudinal.loc[gap.between(*FOLLOWUP_DAYS) & longitudinal["anchor_v1"].lt(longitudinal["anchor_v2"])]
    for name, path in paths.items():
        state = path.stat()
        if snapshots[name] != (state.st_size, state.st_mtime_ns, state.st_dev, state.st_ino):
            raise ValueError("A source changed during loading.")
    return frame, spec, sources, paired, len(longitudinal)


def followup_association(frame, before_window_count, *, preflight, draws):
    import numpy as np

    counts = {"common_before_interval_window": before_window_count, "common_after_interval_window": len(frame)}
    result = {"cohort_counts": counts, "interval_window_days": list(FOLLOWUP_DAYS),
              "test_only": True, "treatment_adjusted": False,
              "scope": "Shared HPP test people with date-aligned V1/V2 BMI and repeated seated pressure; observational."}
    if len(frame) < 100:
        return {**result, "status": "insufficient_longitudinal_support", "minimum_n": 100}
    if preflight:
        return {**result, "status": "preflight_ready"}
    age, sex, years = frame["age"].to_numpy(), frame["sex"], frame["gap_days"].to_numpy() / 365.25
    start_bmi, start_bp = frame["bmi_v1"].to_numpy(), frame["target_v1"].to_numpy()
    change_bmi = frame["bmi_v2"].to_numpy() - start_bmi
    change_bp = frame["target_v2"].to_numpy() - start_bp
    between = np.column_stack((slope_design(start_bmi, age, sex), years))
    within = np.column_stack((slope_design(change_bmi, age, sex), years))

    def estimate(weights):
        return (numeric_slope(between, start_bp, weights), numeric_slope(within, change_bp, weights))

    point = estimate(np.ones(len(frame)))
    rng = np.random.default_rng(20261213)
    boot = np.array([estimate(np.bincount(rng.integers(0, len(frame), size=len(frame)), minlength=len(frame)))
                     for _ in range(draws)])
    return {**result, "status": "scored", "median_interval_days": float(frame["gap_days"].median()),
            "adjusted_for": ["baseline age", "sex", "interval between dated BP readings"],
            "unit": "mmHg per 5 kg/m²", "between_v1": point_interval(point[0], boot[:, 0]),
            "within_change": point_interval(point[1], boot[:, 1]),
            "within_minus_between": point_interval(point[1] - point[0], boot[:, 1] - boot[:, 0], BMI_MARGIN),
            "bootstrap_unit": "Paired participant across both estimands.", "draws": draws}


def setup(base):
    names = ("repeat_labels", "score_matrix", "tabicl_arm", "run_non_cbc_matrix",
             "run_repeat_labels", "run_nhanes_repeat_labels")
    return {name: hashlib.sha256((base / f"{name}.py").read_bytes()).hexdigest() for name in names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("hpp", "nhanes"), required=True)
    parser.add_argument("--base-dir", type=Path, required=True, help="Study modules.")
    parser.add_argument("--pilot-dir", type=Path, help="HPP loader modules.")
    parser.add_argument("--pheno-root", type=Path, default=Path(os.environ["HPP_ROOT"]))
    parser.add_argument("--data-dir", type=Path, help="Staged public NHANES XPT files, needed for NHANES.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-from", type=Path, help="Preflight aggregate. When absent, only eligibility is evaluated.")
    args = parser.parse_args()
    if not os.environ.get("JOB_ID", "").isdigit():
        parser.error("Run on an authorized Weizmann SGE compute node.")
    if args.output.exists():
        parser.error("Use a fresh aggregate output path.")
    if (args.source == "hpp" and args.pilot_dir is None) or (args.source == "nhanes" and args.data_dir is None):
        parser.error("Supply the declared source path.")
    os.umask(0o077)
    from threadpoolctl import threadpool_limits

    try:
        dependencies = setup(args.base_dir.resolve())
        if args.source == "hpp":
            frame, spec, sources, longitudinal, before_window_count = hpp_input(args.pheno_root, args.pilot_dir)
            eligibility_v2 = followup_association(longitudinal, before_window_count, preflight=True, draws=DRAWS)
        else:
            frame, spec, sources = nhanes_input(args.data_dir)
            eligibility_v2 = None
        preflight = evaluate_budget(frame, spec, preflight=True, draws=DRAWS)
        envelope = {
            "aggregate_only": True, "source": args.source, "status": preflight["status"],
            "sources": sources, "dependencies_sha256": dependencies,
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "association_v1_v2": eligibility_v2, "pressure_reading_budget": preflight,
        }
        if args.confirm_from:
            original_bytes = args.confirm_from.read_bytes()
            if json.loads(original_bytes) != envelope or preflight["status"] != "preflight_ready":
                raise ValueError("The scoring input does not match a successful eligibility preflight.")
            with threadpool_limits(limits=1):
                output = evaluate_budget(frame, spec, preflight=False, draws=DRAWS)
                if eligibility_v2 and eligibility_v2["status"] == "preflight_ready":
                    envelope["association_v1_v2"] = followup_association(
                        longitudinal, before_window_count, preflight=False, draws=DRAWS)
            envelope.update({"status": "scored", "pressure_reading_budget": output,
                             "confirmation_preflight_sha256": hashlib.sha256(original_bytes).hexdigest()})
        payload = json.dumps(envelope, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (ArithmeticError, OSError, ImportError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.error(f"Reading budget run stopped ({type(error).__name__}). No participant rows written.")


if __name__ == "__main__":
    main()
