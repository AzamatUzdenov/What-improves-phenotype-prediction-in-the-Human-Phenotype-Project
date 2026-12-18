"""Compute retrieval scores for the matched microbiome profiles."""

import hashlib
from collections import defaultdict

import numpy as np

PANELS = ("sgb", "urs")
SEED = 20261202


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def clr(matrix):
    if matrix.ndim != 2 or not np.isfinite(matrix).all() or np.min(matrix) < 0:
        raise ValueError("Expected nonnegative, finite abundance matrices.")
    sums = matrix.sum(axis=1)
    if (sums <= 0).any():
        raise ValueError("Every selected sample must have positive total abundance.")
    closed = matrix / sums[:, None]
    zeros = closed == 0
    delta = closed[~zeros].min() / 2
    factors = 1 - zeros.sum(axis=1) * delta
    if (factors <= 0).any():
        raise ValueError("Multiplicative replacement does not preserve positivity.")
    adjusted = np.where(zeros, delta, closed * factors[:, None])
    logarithms = np.log(adjusted)
    return logarithms - logarithms.mean(axis=1, keepdims=True)


def candidate_sets(cohort, large, small):
    grouped = defaultdict(list)
    depths = np.array([float(row["gallery_nonhuman_reads"]) for row in cohort])
    for index, row in enumerate(cohort):
        if row["gallery_batch"] and np.isfinite(depths[index]) and depths[index] > 0:
            grouped[row["gallery_batch"]].append(index)
    sizes = len(cohort)
    generator = np.random.default_rng(SEED)
    for query, row in enumerate(cohort):
        possible = np.array(grouped[row["gallery_batch"]], dtype=int)
        if len(possible) < large or query not in possible or sizes < large:
            continue
        difference = abs(np.log(depths[possible]) - np.log(depths[query]))
        closest = possible[np.lexsort((possible, difference))]
        matched = closest[closest != query][:large - 1]
        sampled = generator.choice(sizes - 1, size=large - 1, replace=False)
        random = sampled + (sampled >= query)
        yield query, {
            "matched_large": matched,
            "random_large": random,
            "random_small": random[:small - 1],
        }


def outcomes(query, truth, alternatives):
    target = np.square(query - truth).sum()
    ranks = np.square(alternatives - query).sum(axis=1)
    less = (ranks < target).sum()
    tied = 1 + (ranks == target).sum()
    return [
        float(np.clip((cut - less) / tied, 0, 1)) for cut in (1, 5, 10)
    ] + [float(np.mean(1 / np.arange(less + 1, less + tied + 1)))]


def test(cohort, profiles, large, small, draws):
    condition_names = ("matched_large", "random_large", "random_small")
    keys = [f"{method}_{condition}" for method in PANELS for condition in condition_names]
    metrics = ("recall_1", "recall_5", "recall_10", "mrr")
    records = []
    for index, candidates in candidate_sets(cohort, large, small):
        rows = []
        for method in PANELS:
            query, gallery = profiles[method]
            for key in condition_names:
                rows.append(outcomes(query[index], gallery[index], gallery[candidates[key]]))
        records.append(rows)
    count = len(records)
    data = {"selected_people": count, "input_people": len(cohort), "candidate_sizes": [small, large]}
    if count < 50:
        return dict(data, status="insufficient_common_query_support")
    array = np.asarray(records)
    metric_scores = {key: dict(zip(metrics, array[:, index, :].mean(axis=0).tolist())) for index, key in enumerate(keys)}
    a, b, c, d, e, f = array.transpose(1, 0, 2)
    effects = {
        "matched_by_representation": (d - e) - (a - b),
        "matching_sgb": a - b,
        "matching_urs": d - e,
        "larger_random_gallery_sgb": b - c,
        "larger_random_gallery_urs": e - f,
    }
    rng = np.random.default_rng(SEED)
    sampled = np.stack(list(effects.values()), axis=1)
    distribution = np.array([
        sampled[rng.integers(0, count, size=count)].mean(axis=0)
        for _ in range(draws)
    ])
    lower, upper = np.quantile(distribution, [0.005, 0.995], axis=0)
    result = {}
    for index, key in enumerate(effects):
        result[key] = {
            metric: {"delta": float(sampled[:, index, m].mean()), "interval_99": [float(lower[index, m]), float(upper[index, m])]}
            for m, metric in enumerate(metrics)
        }
    return dict(data, status="scored", scores=metric_scores, paired=result)
