"""Figures from aggregate results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def pressure_plot(rows, path):
    fig, ax = plt.subplots(figsize=(7, 1.5 + 0.6 * len(rows)), layout="constrained")
    ax.axvline(0, color="0.6", linestyle="--", linewidth=1)
    for y, (model, delta, low, high) in enumerate(rows):
        ax.plot([low, high], [y, y], color="black", linewidth=1.5)
        ax.plot(delta, y, "o", color="black", markersize=6)
    limit = 1.15 * max(abs(bound) for row in rows for bound in row[-2:])
    ax.set(xlim=(-limit, limit), ylim=(len(rows) - 0.4, -0.6),
           xlabel="Difference in mean absolute error (mmHg), 99% interval")
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.set_title("Two blood pressure readings per person minus one", loc="left", pad=10)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def matrix_plot(table, path):
    """Display setup counts. Empty cells have no registered comparison."""
    from math import ceil
    from textwrap import shorten

    header, rows = table[0], table[1:]
    half = ceil(len(rows) / 2)
    fig, axes = plt.subplots(1, 2, figsize=(16, max(5, half * 0.31 + 2.8)))
    fig.subplots_adjust(left=.015, right=.985, top=.90, bottom=.075, wspace=.04)
    fig.text(.018, .967, "Study matrix", size=17, weight="bold", va="top")
    fig.text(.018, .936, "Cells count setups. A setup can cover several conditions. Blank cells are untested.", size=10)
    for ax, block in zip(axes, (rows[:half], rows[half:])):
        ax.set(xlim=(-12, 11.6), ylim=(half, -1.35))
        ax.axis("off")
        ax.text(-11.9, -0.68, "Task", weight="bold", va="center", size=9)
        for col, label in enumerate([*header[1:-1], "Total"]):
            ax.text(col, -0.68, label, ha="center", va="center", weight="bold", size=9)
        ax.axhline(0, color="black", lw=.8)
        for y, (task, *values) in enumerate(block):
            if y % 2:
                ax.axhspan(y, y + 1, color=".95", ec="none")
            label = shorten(task.replace("_", " "), width=60, placeholder="…")
            ax.text(-11.9, y + .5, label, va="center", size=8.6)
            for col, value in enumerate(values):
                if value:
                    ax.text(col, y + .5, str(value), va="center", ha="center", size=8.5,
                            weight="bold" if col == len(values) - 1 else "normal")
        ax.axhline(len(block), color="black", lw=.8)
    fig.text(.018, .043, "M  Measurement      H  History      R  Representation      Q  Recording duration      P  Missing inputs", size=10)
    fig.text(.018, .023, "N  Training size      L  Training labels      D  Population      A  Learning method      F  Modality fusion", size=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)
