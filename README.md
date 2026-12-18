# PhenoBench on HPP

Which changes improve phenotype prediction? We tested **90 tasks** across **10 conditions** in the [Human Phenotype Project](https://doi.org/10.1038/s41591-025-03790-9). We used [PhenoBench task definitions](https://github.com/galsapir/phenobench-benchmark/tree/d6f1f7df32186bd38895d2b5bdaea631c173e3dc) and our own participant splits.

| Question | Code |
| --- | --- |
| Measure blood pressure once in more people or twice in fewer? | [Reading budget](analysis/tasks/run_pressure.py) |
| Does a previous measurement improve the forecast? | [Personal history](analysis/report.py#L86) |
| How much does filtering rare species change the target? | [Species counts](analysis/tasks/run_microbiome_label_matrix.py) · [Correction across visits](analysis/tasks/transfer.py) |
| Does 24 hours of glucose history beat 2 hours? | [Meal windows](analysis/tasks/run_meal_window.py) |

## Explore the design

```sh
python study.py > matrix.csv
```

With Python 3.10+ and no extra packages, this prints the 90 × 10 matrix. Each cell counts [setups](analysis/design.csv) that tested a condition. One setup can cover several columns. Zero means untested.

**M** extra measurement · **H** personal history · **R** representation · **Q** recording duration · **P** missing inputs

**N** training size · **L** label quality · **D** population mix · **A** learning method · **F** combining modalities

## Reproduce the study

Run inside an authorized lab compute job (SGE). Set these variables to absolute paths before starting.

| Variable | Input |
| --- | --- |
| `HPP_ROOT` | Pheno directory with the 10k and v1.2 releases, alongside `10K/warehouse` |
| `LAB_LOADERS` | LabData `DataLoaders` directory with the study versions of the loader scripts |
| `EXTERNAL_DATA` | `nhanes/` with DEMO, BMX and BPX files for [2009–10](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/BPX_F.htm) and [2011–12](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.htm) as `*_F.xpt` and `*_G.xpt`. `but-cgm/` with [BUT CGM 1.0.0](https://doi.org/10.13026/hv8f-3w60), including SHA256SUMS.txt, glucose and meal files in the original folders |
| `PHENOBENCH_TABICL_REGRESSOR_CHECKPOINT` | [TabICL regression weights](https://huggingface.co/jingang/TabICL/blob/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt) |

```sh
python -m pip install -r requirements.txt
python study.py --run /protected/new-output
```

The [runner](analysis/run.py) uses the original analysis code with portable paths and fresh checksums for each run. Choose a new output directory outside the repository.

The [summary code](analysis/report.py) writes `contrasts.csv` (2,825 paired comparisons across 361 setups) and `examples.json` (the four questions above). The 99% intervals apply to individual comparisons. Many comparisons share participants.

Keep data, weights and outputs in the lab.
