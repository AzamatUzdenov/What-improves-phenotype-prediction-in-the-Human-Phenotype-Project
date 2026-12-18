"""NHANES 2009–2012. Compare equal budgets of systolic pressure readings."""
import csv
import os
from pathlib import Path

from experiments.pressure import DRAWS, evaluate_budget
from loaders import nhanes_input, public_inputs
from methods.plots import pressure_plot
from methods.tabicl import CHECKPOINT_HASH_ENV, CHECKPOINT_PATH_ENV, CHECKPOINT_SHA256


def main():
    output = Path("output")
    cache = output.resolve() / "nhanes"
    checkpoint = public_inputs(cache)
    os.environ[CHECKPOINT_PATH_ENV] = str(checkpoint)
    os.environ[CHECKPOINT_HASH_ENV] = CHECKPOINT_SHA256
    os.environ["HF_HUB_OFFLINE"] = "1"

    frame, spec, _ = nhanes_input(cache)
    result = evaluate_budget(frame, spec, preflight=False, draws=DRAWS)
    if result["status"] != "scored":
        raise ValueError(f"NHANES eligibility failed: {result['status']}")

    counts = result["train_counts"]
    test = result["cohort_counts"]["test"]["common"]
    print(f"Training: {counts['full']} × 1 or {counts['half']} × 2. Test: {test}.")
    rows = []
    for model, key in (("Ridge", "linear"), ("TabICL", "tabicl")):
        scores = result["headline_cells"]
        one = scores[f"one_per_full/{key}"]["mae"]
        two = scores[f"mean_separate_half_pair/{key}"]["mae"]
        effect = result["paired_mae"][f"allocation/{key}"]
        delta = effect["estimate"]
        low, high = effect["ci99_pointwise"]
        rows.append([model, one, two, delta, low, high])
        print(f"{model}: ΔMAE {delta:.4f} [{low:.4f}, {high:.4f}] mmHg")

    with (output / "pressure.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "mae_one", "mae_two", "delta_mae", "low99", "high99"])
        writer.writerows(rows)
    pressure_plot([(row[0], *row[3:]) for row in rows], output / "pressure.png")


if __name__ == "__main__":
    main()
