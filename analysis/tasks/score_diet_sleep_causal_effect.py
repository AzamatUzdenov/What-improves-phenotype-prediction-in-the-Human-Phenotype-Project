"""Summaries and uncertainty estimates for the diet and sleep analysis."""

import math
from collections import defaultdict
from statistics import NormalDist, fmean

TASK = "diet_sleep_causal_effect"
REFERENCE = "calibrated_hgb"
COMPARISON = "logistic_ridge"
STRICT = (
    "age", "sex", "bmi", "s0_total_sleep_minutes", "s0_sleep_efficiency_pct",
    "s0_waso_minutes", "s0_rem_pct", "s0_sleep_hr_bpm",
)


class ContractError(ValueError):
    """An input violates an aggregate-report prerequisite."""


def require(condition, message):
    if not condition:
        raise ContractError(message)


def count_small(n):
    return n if n == 0 or n >= 5 else None


def support(rows):
    events = len(rows)
    people = len({row["participant"] for row in rows})
    return {"occasions": count_small(events), "participants": count_small(people)}


def distribution(values):
    return {
        f"p{round(100 * p):02d}": quantile(values, p)
        for p in (0.01, 0.05, 0.5, 0.95, 0.99)
    }


def quantile(values, p):
    data = sorted(values)
    index = p * (len(data) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return data[lo] + (data[hi] - data[lo]) * (index - lo)


def weighted_mean(values, weights):
    total = math.fsum(weights)
    return math.fsum(value * (weight / total) for value, weight in zip(values, weights))


def arm_moments(values, weights):
    mean = weighted_mean(values, weights)
    return mean, weighted_mean([(x - mean) ** 2 for x in values], weights)


def asmd(values0, values1, weights0, weights1):
    m0, v0 = arm_moments(values0, weights0)
    m1, v1 = arm_moments(values1, weights1)
    mean_diff = abs(m1 - m0)
    pooled = math.sqrt((v0 + v1) / 2)
    return (0.0 if mean_diff == 0 else None) if pooled == 0 else mean_diff / pooled


def cluster_summary(values, people):
    require(all(math.isfinite(value) for value in values), "A score is non-finite. Inspect overlap in the lab.")
    estimate = fmean(values)
    clusters = defaultdict(list)
    for person, value in zip(people, values):
        clusters[person].append(value - estimate)
    n, groups = len(values), len(clusters)
    require(groups > 1, "Need more than one participant for cluster inference.")
    se = math.sqrt(groups / (groups - 1) * math.fsum(math.fsum(v) ** 2 for v in clusters.values())) / n
    margin = NormalDist().inv_cdf(0.975) * se
    return {"estimate": estimate, "cluster_se": se, "pointwise_ci95": [estimate - margin, estimate + margin]}


def hajek(rows, weights, field):
    means = [
        weighted_mean([row[field] for row in rows if row["treated"] == arm],
                      [w for row, w in zip(rows, weights) if row["treated"] == arm])
        for arm in (0, 1)
    ]
    n = len(rows)
    denominators = [math.fsum(w for row, w in zip(rows, weights) if row["treated"] == arm) / n for arm in (0, 1)]
    contrast = means[1] - means[0]
    pseudo = []
    for row, weight in zip(rows, weights):
        arm = row["treated"]
        pseudo.append(contrast + (2 * arm - 1) * weight * (row[field] - means[arm]) / denominators[arm])
    return {
        "arm_low_mean": means[0], "arm_high_mean": means[1],
        "high_minus_low": cluster_summary(pseudo, [row["participant"] for row in rows]),
    }
