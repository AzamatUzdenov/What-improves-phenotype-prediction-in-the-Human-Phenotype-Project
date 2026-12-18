"""Print the study design or reproduce the analyses in the protected lab."""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

DESIGN = Path(__file__).resolve().parent / "analysis" / "design.csv"
FACTORS = "MHRQPNLDAF"


def matrix(design):
    counts = defaultdict(Counter)
    for row in design:
        counts[row["task"]].update(row["factors"])
        counts[row["task"]]["setups"] += 1
    yield ["task", *FACTORS, "setups"]
    for task, count in counts.items():
        yield [task, *(count[key] for key in FACTORS), count["setups"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, metavar="OUTPUT", help="new directory in protected storage")
    args = parser.parse_args()
    with DESIGN.open() as stream:
        design = list(csv.DictReader(stream))
    if args.run:
        from analysis.run import reproduce
        reproduce(design, args.run.resolve())
    else:
        csv.writer(sys.stdout, lineterminator="\n").writerows(matrix(design))


if __name__ == "__main__":
    main()
