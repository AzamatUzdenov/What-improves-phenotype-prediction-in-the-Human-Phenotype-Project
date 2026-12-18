"""Compare two fixed HPP species exports in the laboratory, reporting aggregates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hpp.audit_microbiome_lineage import (
    BLOCK_ROWS,
    FROZEN,
    FROZEN_DICTIONARY,
    LEGACY,
    STAGES,
    compare_indices,
    distribution,
    frozen_index,
    is_species,
    overlap,
    profile_values,
    species_dictionary,
    within_root,
)
from hpp.microbiome import (
    KEYS,
    PERSON,
    ROOT,
    count,
    identity_index,
    keyed,
    profile,
    read_source,
)
from hpp.score_microbiome_retrieval import digest

FROZEN_SPECIES = f"{FROZEN}/abundance/metaphlan4/aggregated/metaphlan_abundance_species.parquet"
NAME_FIELDS = ("sample_name", "SampleName", "sample_id")
CLADE, ABUNDANCE, LEVEL = "clade_name", "relative_abundance", "level"
ALPHA_FIELDS = ("full_shannon", "full_richness", "common_shannon", "common_richness", "raw_positive_mass")
RAW_TOLERANCE = 1e-6
CLOSED_TOLERANCE = 1e-8


def schema_contract(parquet, dictionary):
    columns = parquet.schema_arrow.names
    names = [field for field in NAME_FIELDS if field in columns]
    key_fields = [field for field in KEYS if field in columns]
    taxon_fields = [field for field in columns if is_species(field)]
    long_fields = {field: field in columns for field in (CLADE, ABUNDANCE, LEVEL)}
    report = {
        "physical_rows": count(parquet.metadata.num_rows),
        "physical_columns": count(len(columns)),
        "unique_physical_columns": len(set(columns)) == len(columns),
        "name_key_flags": {field: field in names for field in NAME_FIELDS},
        "composite_key_flags": {field: field in key_fields for field in KEYS},
        "long_field_flags": long_fields,
        "full_species_columns": count(len(taxon_fields)),
        "dictionary_species_columns": count(len(set(taxon_fields) & dictionary)),
    }
    wide = (report["unique_physical_columns"] and len(key_fields) == len(KEYS)
            and bool(taxon_fields) and len(columns) == len(KEYS) + len(taxon_fields))
    return taxon_fields if wide else [], report


def numeric_fields(table, names):
    return all(pd.api.types.is_numeric_dtype(table[column]) and not pd.api.types.is_bool_dtype(table[column])
               for column in names)


def close(block):
    positive = np.where(np.isfinite(block) & (block > 0), block, 0.0)
    maxima = positive.max(axis=1)
    scaled = np.divide(positive, maxima[:, None], out=np.zeros_like(positive), where=maxima[:, None] > 0)
    mass = scaled.sum(axis=1)
    return np.divide(scaled, mass[:, None], out=scaled, where=mass[:, None] > 0)


def compare_cells(legacy, frozen, old_rows, new_rows, old_cols, new_cols):
    counts = dict.fromkeys((
        "cells", "both_null", "legacy_only_null", "frozen_only_null", "both_finite", "finite_exactly_equal",
        "finite_within_absolute_tolerance", "both_positive", "positive_legacy_only", "positive_frozen_only",
    ), 0)
    raw_max, relative_max = [], []
    for start in range(0, len(old_rows), BLOCK_ROWS):
        l = legacy[np.ix_(old_rows[start:start + BLOCK_ROWS], old_cols)]
        r = frozen[np.ix_(new_rows[start:start + BLOCK_ROWS], new_cols)]
        ln, rn = np.isnan(l), np.isnan(r)
        lf, rf = np.isfinite(l), np.isfinite(r)
        lp, rp = lf & (l > 0), rf & (r > 0)
        both = lf & rf
        with np.errstate(invalid="ignore"):
            differences = np.where(both, np.abs(r - l), 0.0)
        numbers = [l.size, (ln & rn).sum(), (ln & ~rn).sum(), (rn & ~ln).sum(), both.sum(),
                   (both & (l == r)).sum(), (both & (differences <= RAW_TOLERANCE)).sum(),
                   (lp & rp).sum(), (lp & ~rp).sum(), (rp & ~lp).sum()]
        for key, value in zip(counts, numbers):
            counts[key] += int(value)
        raw_max.extend(differences.max(axis=1)[both.any(axis=1)])
        relative = lp.any(axis=1) & rp.any(axis=1)
        relative_max.extend(np.abs(close(l[relative]) - close(r[relative])).max(axis=1))
    return {
        "paired_specimens": count(len(old_rows)),
        "cell_counts": {key: count(value) for key, value in counts.items()},
        "specimen_max_raw_absolute_difference": distribution(raw_max),
        "specimen_max_closed_fraction_absolute_difference": distribution(relative_max),
        "specimens_with_closed_profile_difference_above_tolerance": count(
            (np.asarray(relative_max) > CLOSED_TOLERANCE).sum()
        ),
    }


def alpha_table(matrix, shared_cols, index):
    result = profile_values(matrix, shared_cols)
    return pd.concat([index.to_frame(index=False).reset_index(drop=True), result], axis=1)


def alpha_differences(joined):
    report = {}
    for field in ALPHA_FIELDS:
        difference = (joined[f"{field}_frozen"] - joined[f"{field}_legacy"]).dropna()
        report[f"frozen_minus_legacy_{field}"] = {
            **distribution(difference),
            "exactly_equal": count(difference.eq(0).sum()),
            "absolute_difference_above_1e_8": count(difference.abs().gt(CLOSED_TOLERANCE).sum()),
        }
    return report


def alpha_comparison(old, new, paired_old, paired_new):
    keys = [PERSON, "cohort", "research_stage"]
    fields = list(ALPHA_FIELDS)
    joined = paired_old[keys + fields].reset_index(drop=True).join(
        paired_new[fields].reset_index(drop=True), lsuffix="_legacy", rsuffix="_frozen",
    )
    comparable = joined["full_shannon_legacy"].notna() & joined["full_shannon_frozen"].notna()
    stage_means = joined.loc[comparable].groupby(keys).mean()
    all_old = old.loc[old["usable_profile"]].groupby(keys)[fields].mean()
    all_new = new.loc[new["usable_profile"]].groupby(keys)[fields].mean()
    release_means = all_old.join(all_new, how="inner", lsuffix="_legacy", rsuffix="_frozen", validate="one_to_one")
    return {
        "paired_sample_differences": alpha_differences(joined),
        "common_valid_sample_participant_stage_differences": alpha_differences(stage_means),
        "all_available_samples_participant_stage_differences": alpha_differences(release_means),
        "usable_legacy_specimens": count(old["usable_profile"].sum()),
        "usable_frozen_specimens": count(new["usable_profile"].sum()),
        "participant_stages_inside_card_ranges": {
            release: {
                "shannon": count(means["full_shannon"].between(0.01, 8.5).sum()),
                "richness": count(means["full_richness"].between(1, 5000).sum()),
            }
            for release, means in (("legacy", all_old), ("official_frozen", all_new))
        },
    }


def run(root):
    root = root.resolve()
    files = {
        "legacy_index": f"{LEGACY}/metadata.parquet", "legacy_species": f"{LEGACY}/metaphlan_species.parquet",
        "frozen_index": f"{FROZEN}/gut_microbiome.parquet", "frozen_species": FROZEN_SPECIES,
        "frozen_bulk_species_dictionary": FROZEN_DICTIONARY,
    }
    paths = {key: within_root(root, path) for key, path in files.items()}
    hashes = {key: digest(path) for key, path in paths.items()}

    def finish(report):
        if {key: digest(path) for key, path in paths.items()} != hashes:
            raise ValueError("A bound static source changed during this audit.")
        return {"schema_version": 1, "aggregate_only": True, "sources": files, "source_sha256": hashes, **report}

    dictionary, description = species_dictionary(paths["frozen_bulk_species_dictionary"])
    if not dictionary:
        raise ValueError("No declared species clades in the frozen dictionary.")
    new_clades, schema = schema_contract(pq.ParquetFile(paths["frozen_species"]), dictionary)
    result = {"frozen_profile_schema": schema, "frozen_dictionary": description}
    if not new_clades:
        return finish({**result, "status": "unsupported_frozen_profile_schema"})
    result["layout"] = "wide_species_with_four_composite_keys"
    result["same_profile_parquet_sha256"] = hashes["legacy_species"] == hashes["frozen_species"]
    old_index = identity_index(paths["legacy_index"])
    new_index = frozen_index(paths["frozen_index"])
    exact, sample_audit = compare_indices(old_index, new_index)
    result["cross_release_sample_keys"] = sample_audit
    try:
        new_frame = keyed(read_source(paths["frozen_species"], KEYS + new_clades))
    except (KeyError, TypeError, ValueError):
        return finish({**result, "status": "unsupported_frozen_profile_keys"})
    if not numeric_fields(new_frame, new_clades):
        return finish({**result, "status": "unsupported_frozen_profile_abundances"})
    new_positions = new_frame.index.get_indexer(old_index.index)
    official_positions = new_frame.index.get_indexer(new_index.index)
    official_in_static = new_frame.index.isin(new_index.index)
    result["frozen_profile_binding"] = {
        "legacy_profile_keys_shared_with_frozen_static": count((new_positions >= 0).sum()),
        "legacy_profile_keys_absent_from_frozen_static": count((new_positions < 0).sum()),
        "frozen_static_keys_absent_from_legacy": count((~new_frame.index.isin(old_index.index)).sum()),
        "frozen_static_keys_outside_official_frozen_index": count((~official_in_static).sum()),
        "official_frozen_index_keys_absent_from_static_file": count((official_positions < 0).sum()),
        "exact_cross_release_named_index_keys_with_static_profiles": count((exact & (new_positions >= 0)).sum()),
    }
    old_clades = [field for field in pq.read_schema(paths["legacy_species"]).names if field not in KEYS]
    if not old_clades or len(old_clades) != len(set(old_clades)) or not all(map(is_species, old_clades)):
        raise ValueError("Legacy matrix does not expose uniquely named species fields.")
    common = sorted(set(old_clades) & set(new_clades) & dictionary)
    result["clade_binding"] = {
        "frozen_species_vs_frozen_dictionary": overlap(set(new_clades), dictionary),
        "legacy_species_vs_frozen_species": overlap(set(old_clades), set(new_clades)),
        "dictionary_verified_common_species": count(len(common)),
        "frozen_clade_set_exactly_matches_frozen_dictionary": set(new_clades) == dictionary,
    }
    if not common:
        return finish({**result, "status": "no_verified_common_species_clades"})
    legacy = profile(paths["legacy_species"], old_index.index, species=True)
    new = new_frame[new_clades].to_numpy(dtype=float, na_value=np.nan)
    lcols, rcols = [pd.Index(clades).get_indexer(common) for clades in (old_clades, new_clades)]
    old_alpha = alpha_table(legacy, pd.Index(old_clades).isin(common), old_index.index)
    new_alpha = alpha_table(new, pd.Index(new_clades).isin(common), new_frame.index)
    result["by_stage"] = {}
    for stage in STAGES:
        old_stage = old_alpha["research_stage"].eq(stage)
        new_stage = new_alpha["research_stage"].eq(stage) & official_in_static
        shared = (new_positions >= 0) & old_stage.to_numpy()
        li_all = np.flatnonzero(shared)
        li = np.flatnonzero(exact & shared)
        ri = new_positions[li]
        result["by_stage"][stage] = {
            "all_shared_static_composite_key_agreement": compare_cells(
                legacy, new, li_all, new_positions[li_all], lcols, rcols,
            ),
            "official_frozen_exact_named_key_agreement": compare_cells(legacy, new, li, ri, lcols, rcols),
            "diversity_agreement": alpha_comparison(old_alpha.loc[old_stage], new_alpha.loc[new_stage],
                                                   old_alpha.iloc[li], new_alpha.iloc[ri]),
        }
    return finish({
        **result,
        "status": "aggregate_frozen_profile_comparison",
        "raw_abs_tolerance": RAW_TOLERANCE, "closed_fraction_abs_tolerance": CLOSED_TOLERANCE,
        "scope": "Static profiles are compared on all shared four-key rows and separately on exact named "
                 "specimens in the official frozen index. Diversity comparisons use the official index for "
                 "frozen eligibility, with release-specific full panels and dictionary-verified common clades. "
                 "Same-specimen agreement cannot establish the author split.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Use a fresh aggregate output path.")
        result = run(args.pheno_root)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"The protected frozen profile audit could not finish ({type(error).__name__}).")


if __name__ == "__main__":
    main()
