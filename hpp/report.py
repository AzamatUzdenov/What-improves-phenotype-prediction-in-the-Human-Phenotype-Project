"""Collect primary comparisons, calibrations and external checks."""
import csv
import json
from collections import defaultdict

from methods.plots import pressure_plot


def recorded_tasks(data):
    return data.get("tasks", data.get("rows", []))


def scored(data, task, setup):
    rows = [r for r in recorded_tasks(data) if r.get("status") == "scored"
            and r["task_id"] == task and r["variant_id"] == setup]
    if len(rows) != 1:
        raise ValueError(f"Expected one result for {task} / {setup}, found {len(rows)}")
    return rows[0]


def estimate(item, value="delta", interval="ci99_pointwise"):
    return [item[value], *item[interval]]


def contrasts(row, data):
    """Yield name, test stratum, difference and pointwise 99% interval."""
    run, task, setup, metric = (row[k] for k in ("run", "task", "setup", "metric"))
    if run == "pressure_hpp_score":
        for key, item in data["pressure_reading_budget"]["paired_r2"].items():
            yield key, "common", *estimate(item)
    elif run == "glucose_hpp_score":
        for key, item in data["prediction_results"]["paired_contrasts"].items():
            yield key, "common", *estimate(item[metric], interval="paired_interval_99")
    elif run in ("tir_nested", "tir_label_quality"):
        for key, item in data["paired"].items():
            # The second nested run also repeated the three older-block contrasts.
            if run == "tir_nested" and key.startswith("older_") != ("older_block" in setup):
                continue
            prefix = "tir_labels:" if run == "tir_label_quality" else ""
            yield prefix + key, "common", *estimate(item, "delta_r2", "ci99")
    elif run == "meal_score":
        item = data["endpoints"][task]["improvement_after_meal_nutrition"][metric]
        yield "meal_nutrition:added_on_cgm", "common", *estimate(item, interval="paired_interval_99")
    elif run == "meal_history_score":
        for key, item in data["endpoints"][task]["paired_contrasts"].items():
            yield "meal_history:" + key, "common", *estimate(item[metric], interval="paired_interval_99")
    elif run.startswith("next_night"):
        for panel in ("primary", "secondary"):
            for key, item in data[panel]["contrasts"].items():
                if key == "model_over_prior_carry" and setup.endswith("discovery"):
                    continue
                if panel == "secondary" and key == "macro_added_on_energy":
                    key = "macro_without_prior_in_matched_subset"
                yield "next_night:" + key, "common", *estimate(item, "delta_r2", "interval_99")
    elif run == "observed_retrieval_score":
        for key, item in data["paired"].items():
            yield "retrieval:" + key, "common", *estimate(item[metric], interval="interval_99")
    elif run == "causal_full_sr_score":
        item = data["paired_aipw_difference_bpm"]
        yield "c1_analogue:nuisance_method", "common", *estimate(item, "estimate", "pointwise_ci99")
    elif run == "migraine_mask_score":
        for key, item in data["paired_contrasts"].items():
            yield "migraine_mask:" + key, "common", *estimate(item)
    else:
        result = scored(data, task, setup)
        strata = result.get("availability", {}).get("test_strata", {})
        for group, panel in {"common": result, **strata}.items():
            for key, item in panel["paired_contrasts"].items():
                # The positive-label nutrition comparison already appears in meal_score.
                if (run == "ppgr_label_score" and not setup.endswith("__signed_floor_test")
                        and key == "nutrition:with_minus_without/positive"):
                    continue
                yield key, group, *estimate(item)


def pressure(results):
    out = {}
    for source in ("hpp", "nhanes"):
        data = results[f"pressure_{source}_score"]["pressure_reading_budget"]
        out[source] = {
            "test_people": data["cohort_counts"]["test"]["common"], "training_people": data["train_counts"],
            "delta_mae_mmHg": {m: estimate(data["paired_mae"][f"allocation/{m}"], "estimate")
                               for m in ("linear", "tabicl")},
        }
    return out


def history(results):
    candidates = defaultdict(list)
    for name, data in results.items():
        if name.endswith("_availability_score"):
            for row in recorded_tasks(data):
                if row.get("optional_panel") == "history" and row.get("status") == "scored":
                    candidates[row["task_id"]].append(row)
    passing = {}
    for task, rows in sorted(candidates.items()):
        originals = [r for r in rows if r["relation_to_original"] == "original_definition"]
        if originals:
            best = min(originals, key=lambda r: (-r["cohort_counts"]["test"]["common"], r["variant_id"]))
            effects = best["paired_contrasts"]
            passing[task] = all(effects[f"availability:values_over_flag/{m}"]["ci99_pointwise"][0] > 0.02
                                for m in ("linear", "boosting"))
    examples = {}
    for task, run, setup, unit, scale in (
        ("lean_body_mass", "chemistry_body_score", "v1_to_v2", "kg", 1000),
        ("femoral_neck_bmd", "card_dxa_score", "dxa_verified_v1_to_v2_current_base", "g/cm²", 1),
        ("vat", "chemistry_body_score", "v1_to_v2", "g", 1),
    ):
        row = scored(results[run], task, setup)
        examples[task] = {
            "test_people": row["cohort_counts"]["test"]["common"], "unit": unit,
            "mae": {k: row["scores"][k]["mae"] / scale
                    for k in ("baseline/full/linear", "carry", "history/full/linear")},
        }
    return {"original_tasks": len(passing), "both_lower_bounds_above_0.02": sum(passing.values()),
            "exceptions": [task for task, ok in passing.items() if not ok], "examples": examples}


def richness(results):
    visit = scored(results["microbiome_label_score"], "gut_species_richness",
                   "legacy_10k_diversity_label_threshold_v2")
    transfer = results["microbiome_cross_visit"]["v1_to_v2"]
    audit = results["microbiome_lineage_audit"]["abundance_audit"]["all_legacy_samples_by_stage"]
    return {
        "mean_retained_fraction_all_visit_two_samples": audit["02_00_visit"]["threshold_mass_fraction"]["mean"],
        "median_species_removed_test": -visit["test_label_agreement"]["median_threshold_minus_full"],
        "test_people": transfer["test_people"], "validation_people": transfer["validation_people"],
        "r2": {k: v["r2"] for k, v in visit["scores"].items()},
        "visit_one_offset": transfer["source_validation_offset_species"],
        "threshold_minus_full_r2": {m: estimate(visit["paired_contrasts"][f"diversity_label:threshold_over_full/{m}"])
                                    for m in ("linear", "boosting")},
        "transferred_minus_full_r2": {m: estimate(item)
                                      for m, item in transfer["residual_transferred_minus_full_r2"].items()},
    }


def glucose(results):
    out = {}
    for source in ("hpp", "but"):
        data = results[f"glucose_{source}_score"]
        prediction = data["prediction_results"]
        within = data["association_results"]["contrasts"]["within_person"]
        out[source] = {
            "test_people": prediction["test_people"], "test_events": prediction["test_events"],
            "r2": {k: v["r2"] for k, v in prediction["scores"].items()},
            "association_people": data["association_results"]["eligible_people"],
            "association_events": data["association_results"]["events"],
            "delta_r2": {m: estimate(prediction["paired_contrasts"][f"duration_{m}"]["r2"],
                                     interval="paired_interval_99") for m in ("ridge", "tcn")},
            # Convert area under the curve over 120 minutes to mean excursion.
            "within_person": {k: [x / 120 for x in estimate(within[k], "coefficient", "ci99")]
                              for k in ("short_adjustment", "long_adjustment", "long_minus_short")},
        }
    return out


def summarize(design, results, output):
    rows = []
    for row in design:
        values = list(contrasts(row, results[row["run"]]))
        if len(values) != int(row["contrasts"]) or len({pair[:2] for pair in values}) != len(values):
            raise ValueError(f"Unexpected comparisons for {row['id']} / {row['task']}")
        rows.extend([row["id"], row["task"], row["setup"], row["factors"], row["metric"], *pair]
                    for pair in values)
    examples = {"pressure": pressure(results), "history": history(results),
                "richness": richness(results), "glucose": glucose(results),
                "ldl": results["ldl_calibration"]["directions"],
                "cgmacros": results["cgmacros_transport"]["results"]}
    with (output / "contrasts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["id", "task", "setup", "factors", "metric", "contrast", "stratum",
                         "delta", "low99", "high99"])
        writer.writerows(rows)
    (output / "examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")
    estimates = [
        (f"{source.upper()}  {model}", *data["delta_mae_mmHg"][key])
        for source, data in examples["pressure"].items()
        for model, key in (("Ridge", "linear"), ("TabICL", "tabicl"))
    ]
    pressure_plot(estimates, output / "pressure.png")
