"""Score an older 10k reported-RunName retrieval variant, inside Weizmann only."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from run_microbiome_matrix import (
    FILES,
    KEYS,
    PERSON,
    RETRIEVAL,
    ROOT,
    V1,
    V2,
    count,
    digest,
    identity_index,
    keyed,
    profile,
    read_source,
)

K = 16
SEED = 20261202
NAMESPACE = "phenobench-legacy-10k-observed-species-run-name-k16-v1"
RUN_TOKEN = re.compile("[A-Za-z0-9][A-Za-z0-9_.-]*")
ARMS = ("presence_random", "presence_same_run", "weighted_random", "weighted_same_run")


def sample_pairs(source):
    sample_index = identity_index(source)
    runs = keyed(read_source(source, columns=KEYS + ["RunName"]))
    if len(runs) != len(sample_index) or not sample_index.index.isin(runs.index).all():
        raise ValueError("Run metadata and sample index disagree.")
    index = sample_index.join(runs, validate="one_to_one").reset_index()
    index["position"] = np.arange(len(index))
    roster = index.loc[
        index["cohort"].str.lower().eq("10k") & index["research_stage"].isin((V1, V2))
    ].copy()
    roster = roster.loc[~roster.duplicated([PERSON, "research_stage"], keep=False)]
    roster["run"] = roster["RunName"].astype("string").str.strip()
    roster = roster.loc[roster["run"].str.fullmatch(RUN_TOKEN, na=False)]
    fields = [PERSON, "sample_id", "run", "position"]
    query = roster.loc[roster["research_stage"].eq(V1), fields]
    gallery = roster.loc[roster["research_stage"].eq(V2), fields]
    pairs = query.merge(gallery, on=PERSON, suffixes=("_query", "_gallery"), validate="one_to_one")
    pairs = pairs.loc[pairs["run_query"].ne(pairs["run_gallery"])].sort_values(PERSON)
    return sample_index, pairs


def positive_profiles(pairs, abundance):
    positions = np.column_stack([pairs["position_query"], pairs["position_gallery"]])
    profiles = abundance[positions]
    bad = np.isinf(profiles).any(axis=2) | (profiles < 0).any(axis=2)
    observed = (profiles > 0).any(axis=2)
    included = (observed & ~bad).all(axis=1)
    coverage = {
        "exact_one_pair_and_different_single_run_tokens": count(len(pairs)),
        "pairs_with_infinite_or_negative_abundance": count(bad.any(axis=1).sum()),
        "pairs_without_positive_species_one_or_both_visits": count((~observed).any(axis=1).sum()),
        "pairs_with_positive_and_usable_profiles": count(included.sum()),
    }
    pairs = pairs.loc[included].copy()
    matched = pairs["run_gallery"].map(pairs["run_gallery"].value_counts()).ge(K).to_numpy()
    pairs = pairs.loc[matched].reset_index(drop=True)
    eligible_profiles = profiles[included][matched]
    coverage["pairs_in_fixed_common_gallery"] = count(len(pairs))
    return pairs, eligible_profiles, coverage


def seed_for(person, candidate_policy):
    value = hashlib.sha256(f"{NAMESPACE}:{SEED}:{person}:{candidate_policy}".encode()).digest()
    return int.from_bytes(value[:16], "big")


def candidate_lists(pairs):
    group_indices = pairs.groupby("run_gallery", sort=True).indices
    eligible = np.arange(len(pairs), dtype=int)
    for i, row in enumerate(pairs.itertuples(index=False)):
        all_other = eligible[eligible != i]
        same_run = np.asarray(group_indices[row.run_gallery])
        same_run = same_run[same_run != i]
        rng = np.random.Generator(np.random.PCG64(seed_for(row.participant_id, "random")))
        random = rng.choice(all_other, size=K - 1, replace=False)
        rng = np.random.Generator(np.random.PCG64(seed_for(row.participant_id, "same_reported_run")))
        matched = rng.choice(same_run, size=K - 1, replace=False)
        yield np.sort(random), np.sort(matched)


def expected_scores(n_greater, n_equal):
    return [
        1.0 / n_equal if n_greater == 0 else 0.0,
        sum(1.0 / rank for rank in range(n_greater + 1, n_greater + n_equal + 1)) / n_equal,
    ]


def rank(query_presence, gallery_presence, query_weight, gallery_weight):
    intersections = (query_presence & gallery_presence).sum(axis=1, dtype=np.int64)
    unions = (query_presence | gallery_presence).sum(axis=1, dtype=np.int64)
    # The true gallery is first; cross multiplication compares the binary
    # Jaccard fractions exactly before randomizing equally ranked items.
    integer_order = intersections * unions[0] - intersections[0] * unions
    presence = expected_scores(int((integer_order > 0).sum()), int((integer_order == 0).sum()))
    numerator = np.minimum(query_weight, gallery_weight).sum(axis=1)
    denominator = np.maximum(query_weight, gallery_weight).sum(axis=1)
    weighted = numerator / denominator
    relative = expected_scores(int((weighted > weighted[0]).sum()), int((weighted == weighted[0]).sum()))
    return presence, relative


def paired_bootstrap(scores, draws):
    labels = ("recall_at_1", "mrr")
    pr, pm, wr, wm = scores.transpose(1, 0, 2)
    effects = {
        "relative_weighting_random": wr - pr,
        "relative_weighting_same_run": wm - pm,
        "same_run_presence": pm - pr,
        "same_run_weighted": wm - wr,
        "relative_weighting_by_same_run": (wm - pm) - (wr - pr),
    }
    deltas = np.stack(list(effects.values()), axis=1)
    estimates = deltas.mean(axis=0)
    rng = np.random.default_rng(SEED)
    worlds = np.array([
        deltas[rng.integers(0, len(scores), size=len(scores))].mean(axis=0)
        for _ in range(draws)
    ])
    bounds = np.quantile(worlds, [0.005, 0.995], axis=0)
    return {
        "scores": {arm: dict(zip(labels, values.tolist())) for arm, values in zip(ARMS, scores.mean(axis=0))},
        "paired": {
            name: {
                label: {"delta": float(estimates[i, j]), "interval_99": bounds[:, i, j].tolist()}
                for j, label in enumerate(labels)
            }
            for i, name in enumerate(effects)
        },
    }


def run(root, preflight, draws):
    folder = root / "gut_microbiome/10k"
    sources = {name: folder / FILES[name] for name in ("index", "species")}
    frozen = {name: digest(path) for name, path in sources.items()}
    sample_index, pairs = sample_pairs(sources["index"])
    matrix = profile(sources["species"], sample_index.index, species=True)
    pairs, raw, coverage = positive_profiles(pairs, matrix)
    del matrix
    result = {
        "task_id": RETRIEVAL,
        "variant_id": NAMESPACE,
        "relation_to_original": "variant",
        "status": "insufficient_common_query_support",
        "aggregate_only": True,
        "source_route": "Pheno/gut_microbiome/10k/{metadata,metaphlan_species}.parquet",
        "source_sha256": frozen,
        "candidate_size_including_true": K,
        "chance": dict(zip(("recall_at_1", "mrr"), expected_scores(0, K))),
        "coverage": coverage,
        "positive_clade_policy": "Positive observed species define presence, and positive weights "
        "are normalized within specimen. Zero or unavailable cells contribute no observed clade. "
        "Reject negative, infinite or entirely nonpositive profiles.",
        "matching_policy": "Candidates are drawn from one fixed gallery pool. Both arms exclude the "
        "true sample from the negative draw. The matched arm requires exact reported gallery "
        "RunName equality. True pairs have different reported runs.",
        "interval_scope": "Paired by query person, conditional on the fixed, shared gallery and "
        "candidate lists. The interval does not account for uncertainty in gallery selection.",
        "claim_scope": "Closed legacy 10k retrieval diagnostic. The reported run lacks verified "
        "BCL and non-human-read depth lineage, so batch/depth-controlled biology is unresolved.",
    }
    if len(pairs) >= 50:
        candidates = list(candidate_lists(pairs))
        candidate_hash = hashlib.sha256()
        for row, (random, matched) in zip(pairs.itertuples(index=False), candidates):
            candidate_hash.update(json.dumps(
                [int(row.participant_id), row.sample_id_query, row.sample_id_gallery,
                 random.tolist(), matched.tolist()]
            ).encode() + b"\n")
        result["candidate_roster_sha256"] = candidate_hash.hexdigest()
        result["status"] = "preflight_ready"
        if not preflight:
            observed = raw > 0
            weights = np.where(observed, raw, 0.0)
            weights /= weights.max(axis=2, keepdims=True)
            weights /= weights.sum(axis=2, keepdims=True)
            queries, gallery = observed[:, 0], observed[:, 1]
            query_weight, gallery_weight = weights[:, 0], weights[:, 1]
            records = []
            for i, (random, matched) in enumerate(candidates):
                random_rows = np.concatenate(([i], random))
                matched_rows = np.concatenate(([i], matched))
                pr, wr = rank(queries[i], gallery[random_rows], query_weight[i], gallery_weight[random_rows])
                pm, wm = rank(queries[i], gallery[matched_rows], query_weight[i], gallery_weight[matched_rows])
                records.append((pr, pm, wr, wm))
            result.update(status="scored", **paired_bootstrap(np.asarray(records), draws))
    if {name: digest(path) for name, path in sources.items()} != frozen:
        raise ValueError("Microbiome source changed during evaluation.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--draws", default=4000, type=int)
    args = parser.parse_args()
    if args.output.exists() or args.draws < 1000:
        parser.error("Use a fresh lab output path and at least 1000 paired draws.")
    try:
        payload = json.dumps(run(args.pheno_root, args.preflight, args.draws), allow_nan=False, indent=2) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, KeyError, TypeError, ValueError, ImportError) as error:
        parser.error(f"The protected profile or cohort contract failed ({type(error).__name__}).")


if __name__ == "__main__":
    main()
