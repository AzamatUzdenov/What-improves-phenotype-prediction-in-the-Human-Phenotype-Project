"""Run the predeclared PhenoBench glucose window study on a compute node."""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from meal_data import (
    BUT_RELEASE,
    CUTOFF_LAG,
    MINUTE,
    SECOND,
    TIMING_TOLERANCE,
    but_meals,
    hpp_meals,
    snapshot,
)
from meal_models import (
    EPOCHS,
    RIDGE_ALPHAS,
    WIDTHS_AND_RATES,
    associations,
    eligible_associations,
    forecast,
    prepare_arrays,
)

CONTRACT = "pb-meal-window-cgm-only-hpp-but-30m-clock5s-v3"
PRIMARY = "meal_ppgr"
HPP_MINIMUM_PER_PARTITION = 80
BUT_MINIMUM_PEOPLE = 30


def load_reference(base_work):
    path = base_work / "run_meal_glucose_eligibility.py"
    specification = importlib.util.spec_from_file_location("pb_reference_meal", path)
    if specification is None or specification.loader is None:
        raise ValueError("The meal loader is missing.")
    reference = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(reference)
    return reference, path


def runtime():
    if os.environ.get("JOB_ID", "").isdigit():
        return "sge"
    if os.environ.get("SLURM_JOB_ID", "").isdigit():
        return "slurm"
    raise ValueError("Run this study in a cluster compute allocation.")


def assess(args):
    reference, path = load_reference(args.base_work)
    source_files = (
        Path(__file__), Path(__file__).with_name("meal_data.py"),
        Path(__file__).with_name("meal_models.py"), path,
    )
    reference_digests = {code.name: reference.file_digest(code) for code in source_files}
    if args.dataset == "hpp":
        records, sources = hpp_meals(args.pheno_root, reference)
    else:
        records, sources = but_meals(args.but_root, reference)
    frozen = snapshot(records, {**sources, "code": reference_digests})
    people, histories, target, nutrients, clock, partitions = prepare_arrays(records)
    counts = frozen["counts"]
    if args.dataset == "hpp":
        scoring_ready = all(counts.get(split, {}).get("people", 0) >= HPP_MINIMUM_PER_PARTITION
                            for split in ("train", "validation", "test"))
        association_rows = partitions == "test"
        minimum_association = HPP_MINIMUM_PER_PARTITION
    else:
        scoring_ready = len(np.unique(people)) >= BUT_MINIMUM_PEOPLE
        association_rows = np.ones(len(people), dtype=bool)
        minimum_association = BUT_MINIMUM_PEOPLE
    association_people = len(eligible_associations(people[association_rows], nutrients[association_rows]))
    result = {
        "contract": CONTRACT,
        "dataset": args.dataset,
        "source": "HPP Pheno 10K + v1.2 POSIX meal variant" if args.dataset == "hpp" else BUT_RELEASE,
        "status": "aggregate_preflight_only" if scoring_ready else "insufficient_complete_window_people",
        "snapshot": frozen,
        "primary_task": PRIMARY,
        "units": {"target": "mg/dL*min", "association": "mg/dL*min per 10g carbohydrate exchanged"},
        "practical_threshold_r2": .02,
        "cutoff_minutes_before_meal": CUTOFF_LAG // MINUTE,
        "nominal_slot_and_label_bracket_tolerance_seconds": TIMING_TOLERANCE // SECOND,
        "target": "positive area above time-zero glucose over 0-120 min, nine 15-minute target coordinates",
        "forecasting": "8 vs 96 15-min native-grid samples ending at least 30 minutes before the meal; "
                       "the 8 samples exactly match the suffix of the 96-sample window; "
                       "match actual observations with up to 5 seconds of nominal slot deviation; "
                       "no input interpolation, both windows stay within the real clock bounds; "
                       "nutrients excluded from prediction; strict complete long-history roster "
                       "with known nutrients, isolated meals and matched observed targets",
        "validation_plan": {"ridge_candidates": len(RIDGE_ALPHAS), "tcn_candidates": len(WIDTHS_AND_RATES),
                            "tcn_fixed_epochs": EPOCHS},
        "association": "separate person-weighted within- and between-person effects; "
                       "fixed macro-energy (4*carbs+4*protein+9*fat) and protein, adjust clock sin/cos, "
                       "premeal summaries for short window and add separate older summaries for long; "
                       "repeated meals with within-person carb variance only; observational",
        "association_preflight": {
            "eligible_people": association_people if association_people >= 5 or association_people == 0 else None,
            "scoring_ready": association_people >= minimum_association,
        },
        "split": "Fixed previous exposed HPP test" if args.dataset == "hpp" else (
            "Independent BUT cohort; 5 outer participant-group folds, "
            "inner fixed participant validation equally shared across methods."
        ),
        "aggregate_only": True,
    }
    if args.phase == "preflight":
        return result
    receipt = json.loads(args.eligibility_receipt.read_text())
    if receipt != result:
        raise ValueError("The preflight receipt and current score roster do not match.")
    if not scoring_ready:
        return result
    if args.phase == "score":
        result["prediction_results"] = forecast(
            people, histories, target, partitions, args.dataset, args.device, args.draws, reference,
        )
        result["association_results"] = associations(
            people[association_rows], histories[association_rows], target[association_rows],
            nutrients[association_rows], clock[association_rows], args.draws, minimum_association,
        )
    result["phase"] = args.phase
    statuses = [result[key]["status"] for key in ("prediction_results", "association_results")
                if key in result]
    result["status"] = "scored" if all(status == "scored" for status in statuses) else "partial"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("preflight", "score"), required=True)
    parser.add_argument("--dataset", choices=("hpp", "but"), required=True)
    parser.add_argument("--base-work", type=Path)
    parser.add_argument("--pheno-root", type=Path, default=Path(os.environ["HPP_ROOT"]))
    parser.add_argument("--but-root", type=Path)
    parser.add_argument("--eligibility-receipt", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.draws < 1000:
        parser.error("Use a fresh aggregate output and at least 1000 bootstrap draws.")
    if args.base_work is None:
        parser.error("Provide the study module directory.")
    if args.dataset == "but" and args.but_root is None:
        parser.error("Specify the location of the staged public BUT release.")
    if (args.phase == "score") != (args.eligibility_receipt is not None):
        parser.error("A matching eligibility receipt is required to score either analysis.")
    try:
        scheduler = runtime()
        result = assess(args)
    except Exception as error:
        print(f"Meal window {args.phase} failed ({type(error).__name__}).", file=sys.stderr)
        return 1
    if args.phase != "preflight":
        result["runtime"] = scheduler
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
