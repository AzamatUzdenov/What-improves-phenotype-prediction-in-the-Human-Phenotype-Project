"""Cluster-only adapters for three PhenoBench tasks on the earlier Pheno/10k export."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hpp.scalar import (
    BASE,
    PERSON,
    PHENO,
    ROOT,
    V1,
    V2,
    legacy_modules,
    spec_for,
    v1_demographics,
)
from hpp.score_microbiome_retrieval import clr, digest, test
from methods.scoring import evaluate_task

KEYS = [PERSON, "cohort", "research_stage", "array_index"]
FILES = {
    "index": "metadata.parquet",
    "species": "metaphlan_species.parquet",
    "sgb": "metaphlan_strain.parquet",
    "urs": "urs.parquet",
}
SHANNON = "gut_shannon_diversity"
RICHNESS = "gut_species_richness"
RETRIEVAL = "gut_microbiome_identity_retrieval"
RELEASE = "Earlier live Weizmann Pheno/gut_microbiome/10k export"
ROUTE = "Pheno/gut_microbiome/10k/"
TARGETS = {
    SHANNON: ("shannon", 0.01, 8.5,
              "Natural-log entropy of positive species abundances, then participant-stage mean"),
    RICHNESS: ("richness", 1, 5000,
               "Count of distinct positive species clades, then participant-stage mean"),
}


def count(value):
    value = int(value)
    return value if value == 0 or value >= 5 else None


def text_key(values):
    if not values.dropna().map(lambda value: isinstance(value, str)).all():
        raise ValueError("Expected string identifiers.")
    result = values.astype("string").str.strip()
    if result.isna().any() or result.eq("").any():
        raise ValueError("Missing canonical identifier.")
    return result


def integer_key(values):
    if not pd.api.types.is_integer_dtype(values.dtype) or values.isna().any():
        raise ValueError("Expected complete integer keys.")
    if values.lt(0).any() or values.gt(np.iinfo(np.int64).max).any():
        raise ValueError("Invalid integer key.")
    return values.astype("int64")


def keyed(frame):
    if not frame.columns.is_unique:
        raise ValueError("Repeated source column.")
    for key in (PERSON, "array_index"):
        frame[key] = integer_key(frame[key])
    for key in ("cohort", "research_stage"):
        frame[key] = text_key(frame[key])
    return frame.set_index(KEYS, verify_integrity=True)


def read_source(path, columns=None):
    # Some source exports store the join keys as a pandas index in parquet metadata.
    # Resolve the physical columns uniformly before constructing the canonical key.
    return pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True)


def identity_index(path):
    frame = keyed(read_source(path, columns=KEYS + ["SampleName"]))
    frame["sample_id"] = text_key(frame.pop("SampleName"))
    if not frame["sample_id"].is_unique:
        raise ValueError("Sample names are not one-to-one with composite keys.")
    return frame


def profile(path, index, species=False):
    frame = keyed(read_source(path))
    if (len(frame) != len(index) or not frame.index.isin(index).all()
            or not index.isin(frame.index).all()):
        raise ValueError("Profiles and metadata do not have the same specimen keys.")
    if not len(frame.columns) or not all(
        pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype)
        for dtype in frame.dtypes
    ):
        raise ValueError("Unexpected abundance schema.")
    if species and not all(
        isinstance(clade, str) and clade.split("|")[-1].startswith("s__")
        and len(clade.split("|")[-1]) > 3 for clade in frame.columns
    ):
        raise ValueError("Species panel contains a non-species or undocumented field.")
    return frame.reindex(index).to_numpy(dtype=np.float64, na_value=np.nan)


def measured_profile(matrix):
    return (
        np.isfinite(matrix).all(axis=1)
        & (matrix >= 0).all(axis=1)
        & (matrix > 0).any(axis=1)
    )


def stage_count(index):
    return {
        stage: count((index.get_level_values("research_stage") == stage).sum())
        for stage in (V1, V2)
    }


def alpha_targets(index, matrix):
    # The alpha labels use observed positive clades. Missing cells have no term
    # in either sum; no row without a positive clade defines a specimen label.
    valid = ~np.isinf(matrix).any(axis=1) & ~(matrix < 0).any(axis=1) & (matrix > 0).any(axis=1)
    abundance = np.nan_to_num(matrix[valid], copy=False, nan=0.0)
    maxima = abundance.max(axis=1)
    scaled = abundance / maxima[:, None]
    relative = scaled / scaled.sum(axis=1, keepdims=True)
    log_relative = np.zeros_like(relative)
    np.log(relative, out=log_relative, where=relative > 0)
    data = index[valid].to_frame(index=False)[[PERSON, "research_stage"]]
    data["shannon"] = -(relative * log_relative).sum(axis=1)
    data["richness"] = (abundance > 0).sum(axis=1)
    return data.groupby([PERSON, "research_stage"], as_index=False).agg(
        shannon=("shannon", "mean"), richness=("richness", "mean"),
    ), valid


def scalar(paths, index, matrix, args, *, frozen_route=None):
    # The demographic adapter only retains the 10k cohort and normalizes
    # participant IDs to strings. Apply the same cohort and ID contract here.
    ten_k = np.asarray(index.get_level_values("cohort").str.lower() == "10k", dtype=bool)
    eligible_index = index[ten_k]
    labels, valid = alpha_targets(eligible_index, matrix if ten_k.all() else matrix[ten_k])
    labels[PERSON] = labels[PERSON].astype("string")
    qt, _, _ = legacy_modules(args.pilot_dir)
    demo, _ = v1_demographics(paths, qt)
    tasks = []
    for task, (field, lower, upper, description) in TARGETS.items():
        if task not in args.tasks:
            continue
        eligible = labels.loc[labels[field].between(lower, upper)]
        for stage, variant, horizon in (
            (V1, "legacy_10k_same_stage_v1_demographics", "same-stage V1 recovery"),
            (V2, "legacy_10k_v1_to_v2_demographics", "V1 demographic inputs to V2 stage"),
        ):
            if frozen_route:
                variant = variant.replace("legacy_10k_", "official_v12_", 1)
            outcome = eligible.loc[eligible["research_stage"].eq(stage), [PERSON, field]]
            frame = outcome.rename(columns={field: "target"}).merge(
                demo[[PERSON, *BASE]], on=PERSON, how="left", validate="one_to_one",
            )
            spec = spec_for(
                task, variant, description, frozen_route or ROUTE + FILES["species"], horizon,
                relation="original_definition" if frozen_route else "variant",
                time_policy="Canonical research stages only. No target profile, taxa, prior "
                "value, batch, depth, or diet is an input. Use V1 demographics in both horizons.",
            )
            spec["source_release"] = "HPP v1.2 indexed MetaPhlAn 4 species export" if frozen_route else RELEASE
            spec["source_snapshot"] = (
                "Official v1.2 index, one canonical value per sample and species. The target uses the card's "
                "observed-positive profile formula and participant-stage mean. This is a project split. "
                "Author raw duplicate handling, label release, diet panel and split are not established."
                if frozen_route else
                "An older narrower cohort/taxonomy export. Exact author diet panel/split "
                "are unbound. Alpha labels use recorded positive clades; absent cells do "
                "not contribute. Specimen chronology is not verified for a LOCF arm."
            )
            tasks.append(evaluate_task(frame, spec, preflight=args.preflight, draws=args.draws))
    return tasks, {"usable_species_profile_rows": stage_count(eligible_index[valid])}


def official_species(args):
    from hpp.audit_frozen_microbiome_profiles import FROZEN_SPECIES
    from hpp.audit_microbiome_lineage import (
        FROZEN,
        FROZEN_DICTIONARY,
        frozen_index,
        species_dictionary,
    )

    audit = json.loads(args.official_species_audit.read_text())
    binding = audit["frozen_profile_binding"]
    if (
        audit.get("status") != "aggregate_frozen_profile_comparison"
        or audit.get("aggregate_only") is not True
        or binding["official_frozen_index_keys_absent_from_static_file"] != 0
        or not audit["clade_binding"]["frozen_clade_set_exactly_matches_frozen_dictionary"]
    ):
        raise ValueError("Official index or species dictionary is unbound.")
    for stage in (V1, V2):
        cells = audit["by_stage"][stage]["official_frozen_exact_named_key_agreement"]["cell_counts"]
        if (cells["both_finite"] != cells["finite_exactly_equal"] or cells["legacy_only_null"] != 0
                or cells["frozen_only_null"] != 0):
            raise ValueError("The accepted same-sample equivalence check failed.")
    inputs = {key: args.pheno_root / value for key, value in {
        "events": PHENO["events"], "bmi": PHENO["bmi"], "frozen_index": f"{FROZEN}/gut_microbiome.parquet",
        "frozen_species": FROZEN_SPECIES, "frozen_bulk_species_dictionary": FROZEN_DICTIONARY,
    }.items()}
    hashes = {key: digest(path) for key, path in inputs.items()}
    if any(hashes[key] != audit["source_sha256"][key] for key in inputs if key.startswith("frozen_")):
        raise ValueError("Official source differs from the accepted audit.")
    index = frozen_index(inputs["frozen_index"]).index
    matrix = keyed(read_source(inputs["frozen_species"]))
    clades, _ = species_dictionary(inputs["frozen_bulk_species_dictionary"])
    if not index.isin(matrix.index).all() or set(matrix.columns) != clades:
        raise ValueError("Official species keys or dictionary do not cover the targets.")
    if any(not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype) for dtype in matrix.dtypes):
        raise ValueError("Unexpected official species abundance type.")
    values = matrix.reindex(index).to_numpy(dtype=float, na_value=np.nan)
    tasks, coverage = scalar(inputs, index, values, args, frozen_route=f"Pheno/{FROZEN_SPECIES}")
    if {key: digest(path) for key, path in inputs.items()} != hashes:
        raise ValueError("An official source changed during evaluation.")
    return {
        "mode": "preflight" if args.preflight else "evaluation", "aggregate_only": True,
        "contract": "official-v12-metaphlan4-species-targets", "preflight": args.preflight,
        "source_sha256": hashes, "source_audit_sha256": digest(args.official_species_audit),
        "coverage": coverage, "tasks": tasks,
    }


def technical_binding(path):
    """An authorized source owner must supply exact fields, not inferred depth proxies."""
    binding = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(binding, dict)
            or binding.get("contract") != "exact_specimen_nonhuman_reads_and_bcl_id"
            or binding.get("sample_key") != "SampleName"
            or not isinstance(binding.get("provenance_reference"), str)
            or not binding["provenance_reference"].strip()):
        raise ValueError("Missing authoritative sample metadata provenance.")
    # Bind the exact file next to its manifest; do not accept implicit or relative traversal.
    name = binding["filename"]
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".parquet"):
        raise ValueError("Invalid technical metadata file binding.")
    source = path.parent / name
    source_digest = digest(source)
    if source_digest != binding["sha256"]:
        raise ValueError("Technical metadata checksum differs from the binding.")
    data = read_source(source, columns=["sample_id", "bcl_id", "nonhuman_reads"])
    if digest(source) != source_digest:
        raise ValueError("Technical metadata changed during the read.")
    data["sample_id"] = text_key(data["sample_id"])
    # Null single-batch IDs or depths are allowed to mark a whole stage unassessable.
    nonnull = data["bcl_id"].notna() & data["bcl_id"].astype("string").str.strip().ne("")
    data.loc[nonnull, "bcl_id"] = text_key(data.loc[nonnull, "bcl_id"])
    data.loc[~nonnull, "bcl_id"] = pd.NA
    for value in data["nonhuman_reads"].dropna():
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number))
                or not np.isfinite(value) or value < 0 or value > 2 ** 53 or int(value) != value):
            raise ValueError("Invalid non-human-read count.")
    return data.set_index("sample_id", verify_integrity=True), source_digest


def pair_index(index, technical, assay_ok):
    visit = index.reset_index()
    visit["position"] = np.arange(len(visit))
    visit = visit.loc[visit["research_stage"].isin((V1, V2))].copy()
    visit = visit.join(technical, on="sample_id", validate="one_to_one")
    visit["exact"] = visit["nonhuman_reads"].notna() & visit["bcl_id"].notna()
    group = [PERSON, "research_stage"]
    usable = visit.loc[visit.groupby(group)["exact"].transform("all")].copy()
    if usable.duplicated(group + ["sample_id"]).any():
        raise ValueError("Candidate specimen identity is ambiguous.")
    usable = usable.sort_values(["nonhuman_reads", "sample_id"], ascending=[False, True])
    selected = usable.drop_duplicates(group, keep="first")
    # Never replace the selected maximum by a lower-depth specimen after assay QC.
    selected = selected.loc[
        (selected["nonhuman_reads"] > 0) & assay_ok[selected["position"].to_numpy()]
    ]
    columns = [PERSON, "position", "bcl_id", "nonhuman_reads"]
    query = selected.loc[selected["research_stage"].eq(V1), columns]
    gallery = selected.loc[selected["research_stage"].eq(V2), columns]
    pairs = query.merge(
        gallery, on=PERSON, suffixes=("_query", "_gallery"), validate="one_to_one",
    ).sort_values(PERSON)
    return pairs, count((~visit.groupby(group)["exact"].all()).sum())


def retrieval(index, matrices, args):
    assay_ok = np.logical_and.reduce([measured_profile(matrix) for matrix in matrices.values()])
    source_only = index.index[assay_ok].to_frame(index=False)
    eligible = source_only.loc[source_only["research_stage"].isin((V1, V2))]
    possible = eligible.groupby(PERSON)["research_stage"].nunique().eq(2).sum()
    result = {
        "task_id": RETRIEVAL,
        "variant_id": "legacy_10k_batch_depth_by_representation",
        "relation_to_original": "variant",
        "source_release": RELEASE,
        "source_route": ROUTE,
        "primary_metric": "recall_1",
        "common_valid_profile_rows": stage_count(index.index[assay_ok]),
        "people_with_both_stages_before_exact_depth_selection": count(possible),
        "representation_feature_counts": {name: matrix.shape[1] for name, matrix in matrices.items()},
        "scope": (
            "Closed 10k-export gallery. All three profiles required; contrasts use SGB and URS. "
            "Matching uses true gallery batch/depth and all intervals condition on the fixed gallery "
            "and candidate draws. This is an acquisition-shortcut diagnostic."
        ),
    }
    if args.depth_binding is None:
        return {**result, "status": "requires_exact_nonhuman_depth_and_batch_binding"}
    technical, source_hash = technical_binding(args.depth_binding)
    pairs, incomplete = pair_index(index, technical, assay_ok)
    result.update({
        "depth_binding_sha256": source_hash, "participant_stage_without_exact_metadata": incomplete,
        "paired_people": count(len(pairs)),
    })
    support = pairs["bcl_id_gallery"].map(pairs["bcl_id_gallery"].value_counts()).ge(args.large).sum()
    if len(pairs) < args.large or support < 50:
        return {**result, "status": "insufficient_common_query_support", "selected_people": count(support)}
    if args.preflight:
        return {**result, "status": "preflight_ready", "selected_people": count(support)}
    cohort = [
        {"gallery_batch": row.bcl_id_gallery, "gallery_nonhuman_reads": row.nonhuman_reads_gallery}
        for row in pairs.itertuples(index=False)
    ]
    profiles = {}
    for name in ("sgb", "urs"):
        matrix = matrices[name]
        positions = np.concatenate([pairs["position_query"], pairs["position_gallery"]])
        transformed = clr(matrix[positions])
        profiles[name] = tuple(np.split(transformed, 2))
    return {**result, **test(cohort, profiles, args.large, args.small, args.draws)}


def run(args):
    root = args.pheno_root / "gut_microbiome/10k"
    use_retrieval = RETRIEVAL in args.tasks
    use_scalar = bool(set(args.tasks) & TARGETS.keys())
    inputs = {name: root / FILES[name] for name in (
        FILES if use_retrieval else ("index", "species")
    )}
    if use_scalar:
        inputs.update({name: args.pheno_root / PHENO[name] for name in ("events", "bmi")})
    source_hashes = {name: digest(path) for name, path in inputs.items()}
    index = identity_index(inputs["index"])
    species = profile(inputs["species"], index.index, species=True)
    results = []
    coverage = {"index_rows": stage_count(index.index)}
    if use_scalar:
        evaluated, alpha_coverage = scalar(inputs, index.index, species, args)
        coverage.update(alpha_coverage)
        results.extend(evaluated)
    if use_retrieval:
        try:
            matrices = {"species": species}
            matrices.update({name: profile(inputs[name], index.index) for name in ("sgb", "urs")})
            results.append(retrieval(index, matrices, args))
        except (KeyError, OSError, TypeError, ValueError, OverflowError):
            results.append({
                "task_id": RETRIEVAL,
                "variant_id": "legacy_10k_batch_depth_by_representation",
                "relation_to_original": "variant",
                "source_release": RELEASE,
                "status": "protected_retrieval_source_or_binding_failed",
            })
    if {name: digest(path) for name, path in inputs.items()} != source_hashes:
        raise ValueError("Source changed during evaluation.")
    return {"aggregate_only": True, "preflight": args.preflight,
            "source_sha256": source_hashes, "coverage": coverage, "tasks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheno-root", default=ROOT, type=Path)
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task", dest="tasks", action="append", choices=(*TARGETS, RETRIEVAL))
    parser.add_argument("--depth-binding", type=Path)
    parser.add_argument("--official-species-audit", type=Path,
                        help="Verified aggregate audit for the official indexed species export.")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--large", type=int, default=256)
    parser.add_argument("--small", type=int, default=64)
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    args.tasks = args.tasks or ([*TARGETS] if args.official_species_audit is not None else [*TARGETS, RETRIEVAL])
    if args.official_species_audit is not None and (RETRIEVAL in args.tasks or args.depth_binding is not None):
        parser.error("The official species source covers diversity targets only.")
    if args.output.exists() or not 10 <= args.small < args.large or args.draws < 1000:
        parser.error("Use a fresh output filename and valid candidate sizes and resampling count.")
    try:
        report = official_species(args) if args.official_species_audit is not None else run(args)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, KeyError, TypeError, ValueError, ImportError, OverflowError) as error:
        parser.error(f"The protected profile or evaluation contract failed ({type(error).__name__}). "
                     "No sample identities were returned.")


if __name__ == "__main__":
    main()
