# What improves phenotype prediction in the Human Phenotype Project?

Should we measure blood pressure once in 1,458 people or twice in 729? We tested how choices about data collection, processing and models affect prediction in the [Human Phenotype Project](https://doi.org/10.1038/s41591-025-03790-9) (HPP).

We extended 90 [PhenoBench tasks](https://github.com/galsapir/phenobench-benchmark/tree/d6f1f7df32186bd38895d2b5bdaea631c173e3dc) using study-specific participant splits. The [study plan](hpp/setups.csv) covers 10 conditions, 361 setups and 2,825 paired comparisons.

## What can I reproduce?

- **Without data**, rebuild Table 3. The study covered 342 of the 900 possible task and condition pairs. Each cell counts setups. One setup can test several changes.
- **With public data**, repeat the blood pressure comparison in NHANES and the glucose analyses in BUT CGM and CGMacros. The scripts download the inputs.
- **With authorized HPP access**, run the study pipeline and calculate the results summarized in the report. This requires the lab's data loaders and computing environment.

The repository contains the analysis code and study plan. It excludes participant data, model weights, saved HPP results and the original artwork for the five report figures. The plotting code generates the task matrix and a blood pressure plot.

## Code

| File | Function |
| --- | --- |
| [config.yaml](config.yaml) · [setups.csv](hpp/setups.csv) | Task groups, conditions, seeds and registered comparisons |
| [loaders.py](loaders.py) | Read input files, verify checksums and standardize participant IDs |
| [cohorts.py](methods/cohorts.py) · [visits.py](hpp/visits.py) | Participant splits, visits and time windows |
| [conditions.py](methods/conditions.py) | Modality availability, missing inputs, sample size, population mix and fusion |
| [pressure.py](experiments/pressure.py) | One or two readings per person with the same total number of readings |
| [models.py](methods/models.py) · [tabicl.py](methods/tabicl.py) · [tcn.py](methods/tcn.py) | Ridge, boosting, TabICL and temporal convolutional networks |
| [microbiome_calibration.py](experiments/microbiome_calibration.py) · [ldl_calibration.py](experiments/ldl_calibration.py) | Microbiome and LDL cholesterol calibration |
| [evaluation.py](evaluation.py) | Metrics, paired differences and confidence intervals |
| [runner.py](runner.py) · [report.py](hpp/report.py) · [plots.py](methods/plots.py) | Experiment grid, results and figures |

The matrix columns are extra input (`M`), previous value (`H`), data representation (`R`), recording length (`Q`), missing inputs (`P`), training size (`N`), outcome definition (`L`), training population (`D`), model (`A`) and combined inputs (`F`).

Edit [config.yaml](config.yaml) to select registered comparisons. Setups marked `fixed` always run.

## Public runs

Python 3.12, CPU. Run from the repository root in a clean environment.

```sh
python -m pip install -r requirements.txt
python runner.py
python example.py
```

[example.py](example.py) downloads six NHANES tables and the [TabICL weights](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt). Systolic blood pressure, ages 40–70. [2009–10](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPX_F.htm) for development, [2011–12](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.htm) for testing. [CDC data use](https://www.cdc.gov/nchs/policy/data-user-agreement.html).

Training budget of 1,884 readings. Compare 1,884 people × 1 reading with 942 people × 2 readings. Five half-samples. Test set of 2,412 people. Mean absolute error difference (two minus one), 4,000 paired bootstrap draws.

The expected difference is −0.0352 mmHg for Ridge and −0.0329 mmHg for TabICL. Small numerical differences can occur across machines.

| Command | Output in `output/` |
| --- | --- |
| `python example.py` | `pressure.csv`, `pressure.png` with 99% intervals |
| `python runner.py` | `matrix.csv`, `matrix.png` with setup counts per task and condition. No data required. |
| `python -m experiments.external` | `but.json`, `cgmacros.json` with [glucose comparisons](experiments/external.py). Downloads [BUT CGM 1.0.0](https://doi.org/10.13026/hv8f-3w60) and [CGMacros 1.0.0](https://doi.org/10.13026/3z8q-x658) (about 630 MB). |

## HPP run

Use an authorized Sun Grid Engine (SGE) compute job. Install the same requirements and make the inputs from both public runs available in the lab. Set the following absolute paths.

| Variable | Input |
| --- | --- |
| `HPP_ROOT` | Pheno directory with 10k and v1.2 releases, alongside `10K/warehouse` |
| `LAB_LOADERS` | LabData directory containing `helpers_10k.py`, `CuratedPhenotypeLoader.py` and `MedicalConditionLoader.py` |
| `EXTERNAL_DATA` | Public `output/` directory containing `nhanes/`, `but-cgm/` and `cgmacros.zip` |
| `PHENOBENCH_TABICL_REGRESSOR_CHECKPOINT` | Cached `nhanes/tabicl-regressor-v2-20260212.ckpt` |

```sh
python runner.py --run /protected/new-directory
```

The default run writes all 2,825 paired differences and their pointwise 99% confidence intervals to `contrasts.csv`. The [report code](hpp/report.py) collects the four examples in `examples.json`.

| Report question | Key in `examples.json` |
| --- | --- |
| How should we split 1,458 blood pressure readings? | `pressure` |
| How useful is the last measurement? | `history` |
| Why did accuracy drop after filtering gut species? | `richness` |
| When does a longer glucose recording help? | `glucose` |

The run also produces `matrix.csv`, `matrix.png` and `pressure.png`. Keep HPP data and outputs in the lab.
