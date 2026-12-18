# PhenoBench-HPP

[Human Phenotype Project](https://doi.org/10.1038/s41591-025-03790-9) (HPP). [PhenoBench task definitions](https://github.com/galsapir/phenobench-benchmark/tree/d6f1f7df32186bd38895d2b5bdaea631c173e3dc). Study-specific participant splits.

90 tasks. 10 conditions. 361 setups. 2,825 paired comparisons.

## Code

| File | Function |
| --- | --- |
| [config.yaml](config.yaml) · [setups.csv](hpp/setups.csv) | Task groups, conditions, seeds and registered comparisons |
| [loaders.py](loaders.py) | Input files, checksums and participant identifiers |
| [cohorts.py](methods/cohorts.py) · [visits.py](hpp/visits.py) | Participant splits, visits and time windows |
| [conditions.py](methods/conditions.py) | Modality availability, missing inputs, sample size, population mix and fusion |
| [pressure.py](experiments/pressure.py) | Measurement allocation at fixed cost |
| [models.py](methods/models.py) · [tabicl.py](methods/tabicl.py) · [tcn.py](methods/tcn.py) | Ridge, boosting, TabICL and temporal convolutional networks |
| [microbiome_calibration.py](experiments/microbiome_calibration.py) · [ldl_calibration.py](experiments/ldl_calibration.py) | Microbiome and LDL cholesterol calibration |
| [evaluation.py](evaluation.py) | Metrics, paired differences and confidence intervals |
| [runner.py](runner.py) · [report.py](hpp/report.py) · [plots.py](methods/plots.py) | Experiment grid, results and figures |

Edit [config.yaml](config.yaml) to select registered comparisons. Setups marked `fixed` always run.

## Public runs

Python 3.12, CPU. Run from the repository root in a clean environment.

```sh
python -m pip install -r requirements.txt
python example.py
```

[example.py](example.py) downloads six NHANES tables and the [TabICL weights](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt). Systolic blood pressure, ages 40–70. [2009–10](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPX_F.htm) for development, [2011–12](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.htm) for testing. [CDC data use](https://www.cdc.gov/nchs/policy/data-user-agreement.html).

Training budget of 1,884 readings. Compare 1,884 people × 1 reading with 942 people × 2 readings. Five half-samples. Test set of 2,412 people. Mean absolute error difference (two minus one), 4,000 paired bootstrap draws.

Expected difference in mmHg, rounded to four decimals, is −0.0352 for Ridge and −0.0329 for TabICL.

| Command | Output in `output/` |
| --- | --- |
| `python example.py` | `pressure.csv`, `pressure.png` with 99% intervals |
| `python runner.py` | `matrix.csv`, `matrix.png` with setup counts per task and condition. No data required. |
| `python -m experiments.external` | `but.json`, `cgmacros.json` with [glucose comparisons](experiments/external.py). Downloads [BUT CGM 1.0.0](https://doi.org/10.13026/hv8f-3w60) and [CGMacros 1.0.0](https://doi.org/10.13026/3z8q-x658) (about 630 MB). |

## HPP run

Authorized SGE compute job. Install the same requirements. Set absolute paths in the lab environment.

| Variable | Input |
| --- | --- |
| `HPP_ROOT` | Pheno directory with 10k and v1.2 releases, alongside `10K/warehouse` |
| `LAB_LOADERS` | LabData directory containing `helpers_10k.py`, `CuratedPhenotypeLoader.py` and `MedicalConditionLoader.py` |
| `EXTERNAL_DATA` | Public `output/` directory containing `nhanes/`, `but-cgm/` and `cgmacros.zip` |
| `PHENOBENCH_TABICL_REGRESSOR_CHECKPOINT` | Cached `nhanes/tabicl-regressor-v2-20260212.ckpt` |

```sh
python runner.py --run /protected/new-directory
```

The default configuration writes `contrasts.csv`, `examples.json`, `matrix.csv`, `matrix.png` and `pressure.png`. Intervals are pointwise. Keep HPP data and outputs in the lab.
