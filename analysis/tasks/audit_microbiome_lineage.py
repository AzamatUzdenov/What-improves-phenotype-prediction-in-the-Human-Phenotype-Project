"""Audit HPP microbiome lineage using fixed local tables and dictionaries.

The audit never reads a bulk pointer, emits a specimen key, or fits a model.
The frozen bulk dictionary is a schema reference, not an abundance table.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from run_microbiome_matrix import (
    KEYS,
    PERSON,
    ROOT,
    V1,
    V2,
    count,
    identity_index,
    keyed,
    profile,
    read_source,
    text_key,
)
from score_microbiome_retrieval import digest

LEGACY = "gut_microbiome/10k"
FROZEN = "v1.2/gut_microbiome"
LEGACY_DICTIONARY = f"{LEGACY}/13-gut_microbiome_data_dictionary.csv"
FROZEN_DICTIONARY = f"{FROZEN}/metadata/gut_microbiome__metaphlan_abundance_species_parquet_bulk_dictionary.csv"
FROZEN_MAIN_DICTIONARY = f"{FROZEN}/metadata/gut_microbiome_data_dictionary.csv"
CLUSTER_THRESHOLD = 1e-4
BLOCK_ROWS = 256
PROBABILITIES = (0.01, 0.50, 0.95, 0.99)
SPECIES_DICTIONARY_COLUMNS = (
    "tabular_field_name", "clade_name", "field_name", "column_name", "field_string", "Unnamed: 0", "",
)
STAGES = (V1, V2)


def within_root(root, path):
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("A declared static input resolves outside the Pheno data root.")
    return path


def is_species(label):
    return isinstance(label, str) and label == label.strip() and len(label.rsplit("|", 1)[-1]) > 3 and (
        label.rsplit("|", 1)[-1].startswith("s__")
    )


def species_dictionary(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if not names or len(names) != len(set(names)):
            raise ValueError("The dictionary has missing or duplicate headers.")
        labels = [name for name in SPECIES_DICTIONARY_COLUMNS if name in names]
        if not labels:
            raise ValueError("The dictionary has no recognized clade/field identifier column.")
        candidates = {name: [] for name in labels}
        row_count = 0
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("The dictionary contains a malformed row.")
            row_count += 1
            for name in labels:
                if is_species(row[name]):
                    candidates[name].append(row[name])
    identifier = max(labels, key=lambda name: (sum("|" in clade for clade in candidates[name]), len(candidates[name])))
    clades = candidates[identifier]
    unique = set(clades)
    return unique, {
        "dictionary_rows": count(row_count),
        "identifier_column": identifier,
        "species_rows": count(len(clades)),
        "unique_species_clades": count(len(unique)),
        "duplicate_species_rows": count(len(clades) - len(unique)),
        "species_clades_with_multiple_taxonomy_components": count(sum("|" in clade for clade in unique)),
    }


def overlap(left, right):
    return {
        "left_taxa": count(len(left)),
        "right_taxa": count(len(right)),
        "exact_common_clades": count(len(left & right)),
        "left_only_clades": count(len(left - right)),
        "right_only_clades": count(len(right - left)),
    }


def frozen_index(path):
    frame = keyed(read_source(path, KEYS + ["sample_name"]))
    frame["sample_id"] = text_key(frame.pop("sample_name"))
    if not frame["sample_id"].is_unique:
        raise ValueError("Frozen sample names are not one-to-one with specimen keys.")
    return frame


def compare_indices(legacy, frozen):
    shared = legacy.reset_index().merge(frozen.reset_index(), on="sample_id",
                                         suffixes=("_legacy", "_frozen"), validate="one_to_one")
    agreement = pd.DataFrame({key: shared[f"{key}_legacy"].eq(shared[f"{key}_frozen"]) for key in KEYS})
    exact = agreement.all(axis=1)
    composite = legacy.reset_index().merge(frozen.reset_index(), on=KEYS,
                                           suffixes=("_legacy", "_frozen"), validate="one_to_one")
    exact_names = set(shared.loc[exact, "sample_id"])
    return legacy["sample_id"].isin(exact_names).to_numpy(), {
        "legacy_specimens": count(len(legacy)),
        "frozen_specimens": count(len(frozen)),
        "shared_sample_names": count(len(shared)),
        "legacy_only_sample_names": count(len(legacy) - len(shared)),
        "frozen_only_sample_names": count(len(frozen) - len(shared)),
        "shared_sample_names_with_all_four_keys_equal": count(exact.sum()),
        "shared_sample_names_with_key_mismatches": {
            key: count((~agreement[key]).sum()) for key in KEYS
        },
        "shared_composite_keys": count(len(composite)),
        "shared_composite_keys_with_different_sample_names": count(
            composite["sample_id_legacy"].ne(composite["sample_id_frozen"]).sum()
        ),
        "exact_matches_by_stage": {
            stage: count((exact & shared["research_stage_legacy"].eq(stage)).sum()) for stage in STAGES
        },
    }


def distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return {"n": count(len(values))}
    return {
        "n": count(len(values)),
        "mean": float(values.mean()),
        **{f"p{round(q * 100):02d}": float(value)
           for q, value in zip(PROBABILITIES, np.quantile(values, PROBABILITIES))},
    }


def entropy(probability):
    logged = np.zeros_like(probability)
    np.log(probability, out=logged, where=probability > 0)
    return -(probability * logged).sum(axis=1)


def profile_values(matrix, shared_columns):
    """Return specimen summaries in memory without retaining abundance copies."""
    tables = []
    for start in range(0, len(matrix), BLOCK_ROWS):
        block = matrix[start:start + BLOCK_ROWS]
        matrix_missing = np.isnan(block)
        positive = (block > 0) & np.isfinite(block)
        safe = np.where(positive, block, 0.0)
        positive_count = positive.sum(axis=1)
        bad_entries = np.isinf(block).any(axis=1) | (block < 0).any(axis=1)
        observed = (positive_count > 0) & ~bad_entries
        with np.errstate(over="ignore"):
            raw_mass = safe.sum(axis=1)
        maxima = safe.max(axis=1)
        scaled = np.divide(safe, maxima[:, None], out=np.zeros_like(safe), where=maxima[:, None] > 0)
        scale_mass = scaled.sum(axis=1)
        probability = np.divide(scaled, scale_mass[:, None], out=scaled, where=scale_mass[:, None] > 0)
        common = probability[:, shared_columns]
        common_mass = common.sum(axis=1)
        common_probability = np.divide(common, common_mass[:, None], out=np.zeros_like(common),
                                       where=common_mass[:, None] > 0)
        high_mask = probability > CLUSTER_THRESHOLD
        high_probability = np.where(high_mask, probability, 0.0)
        high_mass = high_probability.sum(axis=1)
        high_closed = np.divide(high_probability, high_mass[:, None], out=np.zeros_like(high_probability),
                                where=high_mass[:, None] > 0)
        tables.append(pd.DataFrame({
            "absent_cells": matrix_missing.sum(axis=1),
            "zero_cells": (block == 0).sum(axis=1),
            "all_cells_absent": matrix_missing.all(axis=1),
            "any_positive": positive_count > 0,
            "bad_entries": bad_entries,
            "usable_profile": observed,
            "complete_profile": observed & ~matrix_missing.any(axis=1),
            "raw_positive_mass": np.where(observed, raw_mass, np.nan),
            "common_mass_fraction": np.where(observed, common_mass, np.nan),
            "full_richness": np.where(observed, positive_count, np.nan),
            "full_shannon": np.where(observed, entropy(probability), np.nan),
            "common_richness": np.where(observed & (common_mass > 0), (common > 0).sum(axis=1), np.nan),
            "common_shannon": np.where(observed & (common_mass > 0), entropy(common_probability), np.nan),
            "threshold_mass_fraction": np.where(observed, high_mass, np.nan),
            "threshold_richness": np.where(observed, high_mask.sum(axis=1), np.nan),
            "threshold_shannon_unclosed": np.where(observed, entropy(high_probability), np.nan),
            "threshold_shannon_closed": np.where(observed & (high_mass > 0), entropy(high_closed), np.nan),
        }))
    if not tables:
        raise ValueError("The source matrix contains no specimens.")
    return pd.concat(tables, ignore_index=True)


def metrics_comparison(rows):
    sides = {
        "common_minus_full_richness": ("common_richness", "full_richness"),
        "common_minus_full_shannon_nats": ("common_shannon", "full_shannon"),
        "threshold_minus_full_richness": ("threshold_richness", "full_richness"),
        "threshold_minus_full_shannon_unclosed_nats": ("threshold_shannon_unclosed", "full_shannon"),
        "threshold_minus_full_shannon_closed_nats": ("threshold_shannon_closed", "full_shannon"),
    }
    return {label: distribution(rows[left] - rows[right]) for label, (left, right) in sides.items()}


def aggregate(rows):
    suspects = rows["usable_profile"] & rows["common_shannon"].isna()
    shared_mean_rows = rows.loc[rows["full_shannon"].notna() & rows["common_shannon"].notna()]
    visit = shared_mean_rows.groupby([PERSON, "research_stage"]).mean(numeric_only=True)
    return {
        "specimens": count(len(rows)),
        "all_cells_absent_specimens": count(rows["all_cells_absent"].sum()),
        "any_positive_specimens": count(rows["any_positive"].sum()),
        "invalid_numeric_specimens": count(rows["bad_entries"].sum()),
        "usable_profiles": count(rows["usable_profile"].sum()),
        "complete_usable_profiles": count(rows["complete_profile"].sum()),
        "usable_profiles_without_a_common_positive_clade": count(suspects.sum()),
        "absent_cells_per_specimen": distribution(rows["absent_cells"]),
        "zero_cells_per_specimen": distribution(rows["zero_cells"]),
        "raw_positive_mass": distribution(rows["raw_positive_mass"]),
        "common_mass_fraction": distribution(rows["common_mass_fraction"]),
        "threshold_mass_fraction": distribution(rows["threshold_mass_fraction"]),
        "full_shannon_nats": distribution(rows["full_shannon"]),
        "full_richness": distribution(rows["full_richness"]),
        "sample_differences": metrics_comparison(rows),
        "participant_stage_mean_differences_on_common_positive_specimens": metrics_comparison(visit),
    }


def run(root, legacy_dictionary, frozen_dictionary):
    root = root.resolve()
    files = {
        "legacy_index": f"{LEGACY}/metadata.parquet",
        "legacy_species": f"{LEGACY}/metaphlan_species.parquet",
        "legacy_dictionary": legacy_dictionary,
        "frozen_index": f"{FROZEN}/gut_microbiome.parquet",
        "frozen_bulk_species_dictionary": frozen_dictionary,
        "frozen_main_dictionary": FROZEN_MAIN_DICTIONARY,
    }
    paths = {key: within_root(root, path) for key, path in files.items()}
    source_hashes = {key: digest(path) for key, path in paths.items()}
    dictionaries = {key: species_dictionary(path) for key, path in paths.items() if key.endswith("dictionary")}
    old_dict, old_summary = dictionaries["legacy_dictionary"]
    frozen_clades, frozen_summary = dictionaries["frozen_bulk_species_dictionary"]
    if not frozen_clades:
        raise ValueError("The frozen species bulk dictionary does not declare species clades.")
    old = identity_index(paths["legacy_index"])
    frozen = frozen_index(paths["frozen_index"])
    exact, key_audit = compare_indices(old, frozen)
    schema = pq.read_schema(paths["legacy_species"])
    old_columns = [name for name in schema.names if name not in KEYS]
    if not old_columns or len(old_columns) != len(set(old_columns)) or not all(map(is_species, old_columns)):
        raise ValueError("Required wide species columns must be unique full labels.")
    common = np.asarray([column in frozen_clades for column in old_columns], dtype=bool)
    labels = old.index.to_frame(index=False)[[PERSON, "research_stage"]].reset_index(drop=True)
    profiles = profile_values(profile(paths["legacy_species"], old.index, species=True), common)
    rows = pd.concat([labels, profiles], axis=1)
    rows["exact_frozen_sample_key"] = exact
    if {key: digest(path) for key, path in paths.items()} != source_hashes:
        raise ValueError("A static source changed during the lineage audit.")
    return {
        "schema_version": 1,
        "status": "aggregate_lineage_audit",
        "aggregate_only": True,
        "source_sha256": source_hashes,
        "sources": {key: str(paths[key].relative_to(root)) for key in paths},
        "species_dictionaries": {
            "legacy": old_summary,
            "frozen_bulk": frozen_summary,
            "frozen_main": dictionaries["frozen_main_dictionary"][1],
        },
        "clade_overlap": {
            "legacy_schema_vs_legacy_dictionary": overlap(set(old_columns), old_dict),
            "legacy_schema_vs_frozen_bulk_dictionary": overlap(set(old_columns), frozen_clades),
            "legacy_schema_vs_frozen_main_dictionary": overlap(set(old_columns), dictionaries["frozen_main_dictionary"][0]),
            "legacy_dictionary_vs_frozen_bulk_dictionary": overlap(old_dict, frozen_clades),
        },
        "sample_key_agreement": key_audit,
        "threshold_diagnostic": {
            "rule": "Strictly greater than 1e-4 after closing the full observed positive species profile.",
            "threshold": CLUSTER_THRESHOLD,
            "meaning": "Reference sensitivity only, informed by the threshold in the published Segev analysis.",
        },
        "abundance_audit": {
            "all_legacy_samples_by_stage": {
                stage: aggregate(rows.loc[rows["research_stage"].eq(stage)]) for stage in STAGES
            },
            "exact_frozen_key_matches_by_stage": {
                stage: aggregate(rows.loc[rows["research_stage"].eq(stage) & rows["exact_frozen_sample_key"]])
                for stage in STAGES
            },
        },
        "scope": "Common clades are the exact full-name intersection of the legacy abundance schema and frozen "
                 "bulk species dictionary. Differences compare legacy values after subsetting, not physical "
                 "frozen abundance values. Missing cells contribute no observed-positive mass. The audit does "
                 "not establish why cells are missing, raw-table duplicate handling, or author release parity.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", type=Path, default=ROOT)
    parser.add_argument("--legacy-dictionary", type=Path, default=Path(LEGACY_DICTIONARY))
    parser.add_argument("--frozen-dictionary", type=Path, default=Path(FROZEN_DICTIONARY))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Use a fresh aggregate output.")
        result = run(args.pheno_root, args.legacy_dictionary, args.frozen_dictionary)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"The protected microbiome audit could not finish ({type(error).__name__}).")


if __name__ == "__main__":
    main()
