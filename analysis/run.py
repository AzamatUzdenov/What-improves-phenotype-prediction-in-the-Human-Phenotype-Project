"""Run the study in order. All task files and outputs stay in the lab."""
import json
import os
from pathlib import Path
import subprocess
import sys

from .report import summarize
from .tasks.provenance import code_hash, receipt, receipt_payload

TASKS = Path(__file__).resolve().parent / "tasks"
PILOT = ("--pilot-dir", TASKS)


def steps(run, hpp, loaders, external, code):
    warehouse = ("--warehouse", hpp.parent / "10K/warehouse", "--stage-helper", loaders / "helpers_10k.py")
    groups = {
        "cbc": ("run_cbc_matrix", *warehouse),
        "scalar": ("run_non_cbc_matrix", *PILOT),
        "chemistry_body": ("run_chemistry_body_matrix", *PILOT),
        "outcomes": ("run_function_status_age", *PILOT),
        "card_dxa": ("run_dxa_bmd_matrix", *PILOT),
        "hmo": ("run_hmo_visit_matrix", *PILOT),
    }
    for name, command in groups.items():
        run(f"{name}_score", *command)

    # Apply the same comparison to each eligible group of tasks.
    for experiment, names in (
        ("history_mask", ["cbc", "scalar", "chemistry_body", "outcomes"]),
        ("half_stability", ["cbc", "scalar", "hmo"]),
        ("age_composition", ["cbc", "scalar", "chemistry_body"]),
        ("fusion", ["scalar", "outcomes"]),
    ):
        for name in names:
            run(f"{name}_{experiment}", *groups[name], experiment=experiment)
    for name in ("cbc", "scalar", "chemistry_body", "outcomes", "card_dxa"):
        run(f"{name}_availability_score", *groups[name], experiment="observed_availability")
        run(f"{name}_availability_routing_score", *groups[name], experiment="availability_routing")
    protocol = json.loads((TASKS / "joint_selection_protocol.json").read_text())
    for name, tasks in protocol["tasks_by_runner"].items():
        flags = [value for task in tasks for value in ("--task", task)]
        run(f"{name}_joint_selection_score", *groups[name], *flags, experiment="joint_selection")

    # Additional clinical endpoints.
    run("outcomes_card_age_score", *groups["outcomes"], "--task", "chronological_age",
        "--chronological-age-exact-source")
    run("outcomes_card_loneliness_score", *groups["outcomes"], "--task", "loneliness_status",
        "--loneliness-exact-source")
    run("hmo_derived_score", "run_hmo_derived_visit", *PILOT)
    run("lipid_assay_historical_score", "run_lipid_assay_matrix", *PILOT, "--historical-window")
    run("hepatic_score", "run_liver_qbox_matrix", *PILOT)
    run("repeat_labels_score", "run_repeat_labels", *PILOT)
    run("vascular_score", "run_vascular_fundus_matrix", *PILOT)
    run("vascular_proxy_score", "run_vascular_fundus_matrix", *PILOT, "--allow-range-only-proxies",
        "--task", "cimt", "--task", "mean_ankle_pressure", "--task", "minimum_bilateral_abi",
        "--task", "thigh_ankle_pwv")
    run("curated_score", "run_curated_status_matrix", *PILOT, "--score")
    run("extended_status_score", "run_extended_status_matrix", *PILOT, "--score",
        "--task", "hyperlipidemia_status", "--task", "t2d_status")
    run("hypothyroidism_score", "run_hypothyroidism_matrix", *PILOT, "--score")
    run("asthma_ibs_score", "run_recorded_asthma_ibs_matrix", *PILOT, "--score")
    run("frozen_fpg_score", "run_frozen_fpg_matrix", *PILOT, "--score")
    migraine = ("run_migraine_sleep_mask", *PILOT, "--reference", "outcomes_score.aggregate.json")
    check = run("migraine_mask_preflight", *migraine)
    run("migraine_mask_score", *migraine, "--mode", "score", "--preflight-receipt", check)

    # Time series and meals.
    duration = ("run_cgm_duration_external_targets", *PILOT, *warehouse)
    check = run("cgm_duration_v2_eligibility", *duration, "--preflight")
    run("cgm_duration_v2_score", *duration, "--score", "--confirm-from", check)
    run("tir_nested", "run_tir_nested_days")
    run("tir_label_quality", "run_tir_nested_days", "--label-quality")
    run("next_night_score", "run_next_night_eligibility", "--score")
    run("next_night_direct_score", "run_next_night_eligibility", "--score", "--direct-hr")
    diet = ("run_diet_sleep_analogue", "--full-sr-panel")
    check = run("causal_full_sr_preflight", *diet)
    run("causal_full_sr_score", *diet, "--score-from", check)
    for name, flags in (("meal", ()), ("meal_history", ("--history-design",))):
        check = run(f"{name}_preflight", "run_meal_glucose_eligibility", *flags)
        run(f"{name}_score", "run_meal_glucose_eligibility", *flags, "--score", "--eligibility-receipt", check)
    labels = ("run_ppgr_label_matrix", "--historical-eligibility", "meal_preflight.aggregate.json",
              "--historical-receipt", "meal_preflight.receipt.json")
    run("ppgr_label_eligibility", *labels)
    run("ppgr_label_score", *labels, "--eligibility-job", os.environ["JOB_ID"], "--expected-stage-hash", code)

    # Microbiome profiles and label transfer.
    run("microbiome_score", "run_microbiome_matrix", *PILOT,
        "--task", "gut_species_richness", "--task", "gut_shannon_diversity")
    run("microbiome_lineage_audit", "audit_microbiome_lineage")
    audit = run("microbiome_frozen_profile_audit", "audit_frozen_microbiome_profiles")
    run("microbiome_official_score", "run_microbiome_matrix", *PILOT, "--official-species-audit", audit)
    run("observed_retrieval_score", "score_observed_microbiome_retrieval")
    micro = ("run_microbiome_label_matrix", *PILOT)
    check = run("microbiome_label_eligibility", *micro, "--preflight")
    base = run("microbiome_label_score", *micro, "--score-from", check)
    shifted = run("microbiome_label_calibration_score", *micro, "--score-from", check, "--calibrate-from", base)
    run("microbiome_cross_visit", "transfer", "--stage", TASKS, "--reference", base, "--calibrated", shifted)

    # Retinal measurements require source checks before scoring.
    audit = run("retinal_source_audit", "audit_quality")
    run("retinal_width_replay", "replay_scaled_width")
    run("retinal_tortuosity_audit", "audit_macular_tables")
    for name, script, flags in (
        ("bound", "run_bound_targets", ("--source-audit", audit, "--source-audit-receipt",
                                       "retinal_source_audit.receipt.json")),
        ("width_bound", "run_scaled_width", ()),
        ("td_bound", "run_bound_td", ()),
        ("eye_budget", "run_eye_budget", ("--reference-dir", ".")),
    ):
        check = run(f"retinal_{name}_eligibility", script, *PILOT, *flags)
        run(f"retinal_{name}_score", script, *PILOT, *flags, "--eligibility", check,
            "--eligibility-receipt", f"retinal_{name}_eligibility.receipt.json")

    # Two comparisons repeated on external data.
    for source, flags in (("hpp", PILOT), ("nhanes", ("--data-dir", external / "nhanes"))):
        pressure = ("run_pressure", "--source", source, "--base-dir", TASKS, *flags)
        check = run(f"pressure_{source}_preflight", *pressure)
        run(f"pressure_{source}_score", *pressure, "--confirm-from", check)
    for source, flags in (("hpp", ()), ("but", ("--but-root", external / "but-cgm"))):
        glucose = ("run_meal_window", "--dataset", source, "--base-work", TASKS, *flags)
        check = run(f"glucose_{source}_preflight", *glucose, "--phase", "preflight")
        run(f"glucose_{source}_score", *glucose, "--phase", "score", "--eligibility-receipt", check)


def reproduce(design, output):
    if not os.environ.get("JOB_ID", "").isdigit():
        raise SystemExit("Use an authorized SGE compute job for --run.")
    if output.is_relative_to(TASKS.parents[1]) or output.exists():
        raise SystemExit("Choose a new protected output directory outside the repository.")
    os.umask(0o077)
    for key in ("HPP_ROOT", "LAB_LOADERS", "EXTERNAL_DATA", "PHENOBENCH_TABICL_REGRESSOR_CHECKPOINT"):
        if not os.getenv(key) or not Path(os.environ[key]).is_absolute():
            raise SystemExit(f"Set {key} to an absolute lab path.")
        Path(os.environ[key]).resolve(strict=True)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.pop("PHENOBENCH_EVALUATION", None)
    sys.path.insert(0, str(TASKS))
    from tabicl_arm import CHECKPOINT_HASH_ENV, CHECKPOINT_SHA256, validate_tabicl_runtime
    os.environ[CHECKPOINT_HASH_ENV] = CHECKPOINT_SHA256
    validate_tabicl_runtime()
    output.mkdir(mode=0o700)
    code = code_hash()

    def run(name, script, *flags, experiment=None):
        print(name, flush=True)
        environment = os.environ.copy()
        if experiment:
            environment["PHENOBENCH_EVALUATION"] = experiment
        result = output / f"{name}.aggregate.json"
        command = [sys.executable, "-B", TASKS / f"{script}.py", *flags, "--output", result]
        subprocess.run(command, cwd=output, env=environment, check=True)
        if code_hash() != code:
            raise RuntimeError("The study code changed during execution.")
        proof = receipt(name, result.read_bytes(), code)
        (output / f"{name}.receipt.json").write_text(json.dumps(proof))
        return result

    steps(run, Path(os.environ["HPP_ROOT"]), Path(os.environ["LAB_LOADERS"]),
          Path(os.environ["EXTERNAL_DATA"]), code)
    needed = {row["run"] for row in design} | {
        "microbiome_cross_visit", "microbiome_lineage_audit", "pressure_nhanes_score", "glucose_but_score"
    }
    results = {k: receipt_payload(output / f"{k}.aggregate.json", output / f"{k}.receipt.json", k)
               for k in sorted(needed)}
    summarize(design, results, output)
