"""Study-specific endpoints, input checks and external comparisons."""
import os

from loaders import ROOT

TASKS = ROOT / "hpp"
PILOT = ("--pilot-dir", TASKS)


def additional_steps(run, groups, warehouse, external, code):
    # Additional clinical endpoints.
    run("outcomes_card_age_score", *groups["outcomes"], "--task", "chronological_age",
        "--chronological-age-exact-source")
    run("outcomes_card_loneliness_score", *groups["outcomes"], "--task", "loneliness_status",
        "--loneliness-exact-source")
    run("hmo_derived_score", "hpp.hmo_derived_visit", *PILOT)
    run("lipid_assay_historical_score", "hpp.lipid_assay", *PILOT, "--historical-window")
    run("ldl_calibration", "experiments.ldl_calibration")
    run("hepatic_score", "hpp.liver_qbox", *PILOT)
    run("repeat_labels_score", "hpp.repeat_labels", *PILOT)
    run("vascular_score", "hpp.vascular_fundus", *PILOT)
    run("vascular_proxy_score", "hpp.vascular_fundus", *PILOT, "--allow-range-only-proxies",
        "--task", "cimt", "--task", "mean_ankle_pressure", "--task", "minimum_bilateral_abi",
        "--task", "thigh_ankle_pwv")
    run("curated_score", "hpp.curated_status", *PILOT, "--score")
    run("extended_status_score", "hpp.extended_status", *PILOT, "--score",
        "--task", "hyperlipidemia_status", "--task", "t2d_status")
    run("hypothyroidism_score", "hpp.hypothyroidism", *PILOT, "--score")
    run("asthma_ibs_score", "hpp.asthma_ibs", *PILOT, "--score")
    run("frozen_fpg_score", "hpp.frozen_fpg", *PILOT, "--score")
    migraine = ("hpp.migraine", *PILOT, "--reference", "outcomes_score.aggregate.json")
    check = run("migraine_mask_preflight", *migraine)
    run("migraine_mask_score", *migraine, "--mode", "score", "--preflight-receipt", check)

    # Time series and meals.
    duration = ("hpp.glucose_duration", *PILOT, *warehouse)
    check = run("cgm_duration_v2_eligibility", *duration, "--preflight")
    run("cgm_duration_v2_score", *duration, "--score", "--confirm-from", check)
    run("tir_nested", "hpp.glucose_windows")
    run("tir_label_quality", "hpp.glucose_windows", "--label-quality")
    run("next_night_score", "hpp.next_night", "--score")
    run("next_night_direct_score", "hpp.next_night", "--score", "--direct-hr")
    diet = ("hpp.diet_sleep_analogue", "--full-sr-panel")
    check = run("causal_full_sr_preflight", *diet)
    run("causal_full_sr_score", *diet, "--score-from", check)
    for name, flags in (("meal", ()), ("meal_history", ("--history-design",))):
        check = run(f"{name}_preflight", "hpp.meal_glucose", *flags)
        run(f"{name}_score", "hpp.meal_glucose", *flags, "--score", "--eligibility-receipt", check)
    labels = ("hpp.meal_labels", "--historical-eligibility", "meal_preflight.aggregate.json",
              "--historical-receipt", "meal_preflight.receipt.json")
    run("ppgr_label_eligibility", *labels)
    run("ppgr_label_score", *labels, "--eligibility-job", os.environ["JOB_ID"], "--expected-stage-hash", code)

    # Microbiome profiles and label transfer.
    run("microbiome_score", "hpp.microbiome", *PILOT,
        "--task", "gut_species_richness", "--task", "gut_shannon_diversity")
    run("microbiome_lineage_audit", "hpp.audit_microbiome_lineage")
    audit = run("microbiome_frozen_profile_audit", "hpp.audit_frozen_microbiome_profiles")
    run("microbiome_official_score", "hpp.microbiome", *PILOT, "--official-species-audit", audit)
    run("observed_retrieval_score", "hpp.score_observed_microbiome_retrieval")
    micro = ("hpp.microbiome_label", *PILOT)
    check = run("microbiome_label_eligibility", *micro, "--preflight")
    base = run("microbiome_label_score", *micro, "--score-from", check)
    shifted = run("microbiome_label_calibration_score", *micro, "--score-from", check, "--calibrate-from", base)
    run("microbiome_cross_visit", "experiments.microbiome_calibration", "--stage", TASKS, "--reference", base, "--calibrated", shifted)

    # Retinal measurements require source checks before scoring.
    audit = run("retinal_source_audit", "hpp.retinal_quality")
    run("retinal_width_replay", "hpp.retinal_replay")
    run("retinal_tortuosity_audit", "hpp.retinal_macula")
    for name, script, flags in (
        ("bound", "hpp.retinal", ("--source-audit", audit, "--source-audit-receipt",
                                       "retinal_source_audit.receipt.json")),
        ("width_bound", "hpp.retinal_width", ()),
        ("td_bound", "hpp.retinal_tortuosity", ()),
        ("eye_budget", "hpp.retinal_budget", ("--reference-dir", ".")),
    ):
        check = run(f"retinal_{name}_eligibility", script, *PILOT, *flags)
        run(f"retinal_{name}_score", script, *PILOT, *flags, "--eligibility", check,
            "--eligibility-receipt", f"retinal_{name}_eligibility.receipt.json")

    # Two comparisons repeated on external data.
    for source, flags in (("hpp", PILOT), ("nhanes", ("--data-dir", external / "nhanes"))):
        pressure = ("experiments.pressure", "--source", source, *flags)
        check = run(f"pressure_{source}_preflight", *pressure)
        run(f"pressure_{source}_score", *pressure, "--confirm-from", check)
    for source, flags in (("hpp", ()), ("but", ("--but-root", external / "but-cgm"))):
        glucose = ("experiments.glucose", "--dataset", source, "--base-work", TASKS, *flags)
        check = run(f"glucose_{source}_preflight", *glucose, "--phase", "preflight")
        run(f"glucose_{source}_score", *glucose, "--phase", "score", "--eligibility-receipt", check)
    run("cgmacros_transport", "experiments.cgmacros", "--csv-archive", external / "cgmacros.zip")
