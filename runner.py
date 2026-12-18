"""Build the study matrix or run the configured comparisons on an SGE worker."""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from hpp.pipeline import PILOT, additional_steps
from hpp.provenance import code_hash, receipt, receipt_payload
from hpp.report import summarize
from loaders import ROOT, config, lab_inputs
from methods.plots import matrix_plot
from methods.tabicl import (
    CHECKPOINT_HASH_ENV,
    CHECKPOINT_SHA256,
    validate_tabicl_runtime,
)

FACTORS = "MHRQPNLDAF"
SUFFIX = {"baseline": "score", "observed_availability": "availability_score",
          "availability_routing": "availability_routing_score"}


def comparisons():
    for condition, groups in config()["comparisons"].items():
        for group in groups:
            name = f"{group}_{SUFFIX.get(condition, condition)}"
            yield name, group, condition, []
    for group, tasks in config()["joint_selection"]["tasks_by_runner"].items():
        flags = [flag for task in tasks for flag in ("--task", task)]
        yield f"{group}_joint_selection_score", group, "joint_selection", flags


def design():
    with (ROOT / config()["setups"]).open() as stream:
        rows = list(csv.DictReader(stream))
    jobs = [name for name, *_ in comparisons()]
    unknown = set(jobs) - {row["run"] for row in rows}
    if unknown or len(jobs) != len(set(jobs)):
        raise ValueError(f"Check duplicated or unsupported comparisons. Unknown jobs: {sorted(unknown)}")
    required = {"outcomes_score", "chemistry_body_score", "card_dxa_score"}
    if missing := required.difference(jobs):
        raise ValueError(f"Baseline runs required for follow-up comparisons: {sorted(missing)}")
    selected = config()["joint_selection"]["tasks_by_runner"]
    for group, tasks in selected.items():
        known = {row["task"] for row in rows if row["run"] == f"{group}_joint_selection_score"}
        if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= known:
            raise ValueError(f"Check joint selection tasks for {group} against the setup registry.")
    included = []
    for row in rows:
        run = row["run"]
        if row["condition"] == "fixed":
            included.append(row)
        elif run in jobs:
            if row["condition"] == "joint_selection":
                group = run.removesuffix("_joint_selection_score")
                if row["task"] not in selected[group]:
                    continue
            included.append(row)
    return included


def matrix(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["task"]].update(row["factors"])
        counts[row["task"]]["setups"] += 1
    yield ["task", *FACTORS, "setups"]
    for task, count in counts.items():
        yield [task, *(count[key] for key in FACTORS), count["setups"]]


def steps(run, hpp, loaders, external, code):
    warehouse = ("--warehouse", hpp.parent / "10K/warehouse", "--stage-helper", loaders / "helpers_10k.py")
    groups = {
        "cbc": ("hpp.cbc", *warehouse),
        "scalar": ("hpp.scalar", *PILOT),
        "chemistry_body": ("hpp.chemistry_body", *PILOT),
        "outcomes": ("hpp.outcomes", *PILOT),
        "card_dxa": ("hpp.bone_density", *PILOT),
        "hmo": ("hpp.hmo_visit", *PILOT),
    }
    for name, group, condition, flags in comparisons():
        experiment = None if condition == "baseline" else condition
        run(name, *groups[group], *flags, experiment=experiment)
    additional_steps(run, groups, warehouse, external, code)


def reproduce(rows, output):
    if not os.environ.get("JOB_ID", "").isdigit() or not os.getenv("QUEUE"):
        raise SystemExit("Use an authorized SGE compute job for --run.")
    if output.is_relative_to(ROOT) or output.exists():
        raise SystemExit("Use a new protected output directory outside the repository.")
    os.umask(0o077)
    hpp, loaders, external = lab_inputs()
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH=str(ROOT))
    os.environ.pop("PHENOBENCH_EVALUATION", None)
    os.environ[CHECKPOINT_HASH_ENV] = CHECKPOINT_SHA256
    validate_tabicl_runtime()
    output.mkdir(mode=0o700)
    code = code_hash()

    def run(name, module, *flags, experiment=None):
        print(name, flush=True)
        environment = os.environ.copy()
        if experiment:
            environment["PHENOBENCH_EVALUATION"] = experiment
        result = output / f"{name}.aggregate.json"
        command = [sys.executable, "-B", "-m", module, *flags, "--output", result]
        subprocess.run(command, cwd=output, env=environment, check=True)
        if code_hash() != code:
            raise RuntimeError("The study code changed during execution.")
        proof = receipt(name, result.read_bytes(), code)
        (output / f"{name}.receipt.json").write_text(json.dumps(proof))
        return result

    steps(run, hpp, loaders, external, code)
    needed = {row["run"] for row in rows} | {
        "microbiome_cross_visit", "microbiome_lineage_audit", "pressure_nhanes_score",
        "glucose_but_score", "ldl_calibration", "cgmacros_transport"
    }
    results = {k: receipt_payload(output / f"{k}.aggregate.json", output / f"{k}.receipt.json", k)
               for k in sorted(needed)}
    summarize(rows, results, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, metavar="DIR", help="run the study in a new protected directory")
    args = parser.parse_args()
    rows = design()
    if args.run:
        output = args.run.resolve()
        reproduce(rows, output)
    else:
        output = Path("output")
        output.mkdir(exist_ok=True)
    table = list(matrix(rows))
    with (output / "matrix.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows(table)
    matrix_plot(table, output / "matrix.png")
    print(f"{len(table)-1} tasks, {len(FACTORS)} conditions, {len(rows)} setups")


if __name__ == "__main__":
    main()
