"""Apply one study condition to a validated task."""

import os

from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits

from evaluation import arm_key, assess, make_contrasts
from methods.cohorts import (
    AVAILABILITY,
    HALF_STABILITY_TARGETS,
    LEARNERS,
    OPTIONAL_TEXT,
    REQUIRED_TEXT,
    SPLITS,
    InputError,
    eligibility_problem,
    half_sample,
    normalize_spec,
    prepare,
)
from methods.conditions import (
    age_composition_experiment,
    age_composition_samples,
    availability_experiment,
    availability_routing,
    evaluate_joint_selection,
    fusion_experiment,
    half_stability_experiment,
    history_mask_experiment,
)
from methods.models import fit_arm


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
        from loaders import config
        protocol = config()["joint_selection"]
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
