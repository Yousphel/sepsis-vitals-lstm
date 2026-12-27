# Missingness-aware LSTM for early sepsis prediction from routine vital signs

Code for the MSc Computer Science thesis *"A Missingness-Aware LSTM for Early Sepsis Prediction from Routine Vital Signs: Cross-Hospital Robustness and Explanation Faithfulness"*, Kwame Nkrumah University of Science and Technology (KNUST), Kumasi, Ghana.

- **Author:** Eric Kofi Nyarkoh Abronoma
- **Supervisor:** Prof. Ussif Najim

## What this study does

The study predicts Sepsis-3 onset 6, 12 and 24 hours ahead from **seven routinely charted vital signs plus age and sex**, with no laboratory data. It compares an LSTM that receives each variable's observation mask and time since last measurement with six baselines: SIRS rule, logistic regression, random forest, XGBoost, GRU, and an imputation-only LSTM.

Models are developed on hospital system A and tested on an internal test set and on an unseen hospital system B. The study also:
- degrades the test data (dropout, gaps, noise);
- tests whether Integrated Gradients explanations are faithful, using a deletion test;
- benchmarks ONNX inference on one CPU thread.

**Main findings (6-hour horizon):**
- **Internal performance:** AUROC 0.731 and AUPRC 0.043 for the proposed model. That is no better than random forest, XGBoost or the GRU.
- **Missingness inputs:** removing them costs 0.093 AUROC.
- **Transfer:** about 0.10 AUROC is lost at the new hospital.
- **Explanations:** about 75% of faithful attribution falls on *measurement patterns* rather than on vital-sign values.

## Data

The study uses the PhysioNet/Computing in Cardiology Challenge 2019 training data: 40,336 ICU patients in sets A and B, open access under CC BY 4.0. **The data are not included in this repository.** Notebook 01 downloads them from the public mirror `s3://physionet-open/challenge-2019/1.0.0/training/`.

Please cite:
- Reyna, M. et al. (2019). *Early prediction of sepsis from clinical data: The PhysioNet/Computing in Cardiology Challenge 2019* (version 1.0.0). PhysioNet. https://doi.org/10.13026/v64v-d857
- Reyna, M. A. et al. (2020). Early prediction of sepsis from clinical data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine, 48*(2), 210–217. https://doi.org/10.1097/CCM.0000000000004145

## Repository structure

```
notebooks/          Kaggle notebooks, run in numerical order
src/sepsis_utils.py Shared code (cleaning, onset recovery, masks/Δt, windows, SIRS, splits).
                    A copy for reading; notebook 02 writes the version the other notebooks import.
results/tables/     Summary results (no patient-level data except 20 de-identified PhysioNet IDs)
results/figures/    Figures made by notebooks 09 and 14
requirements.txt    Python packages with pinned versions (from notebook 00)
CITATION.cff        How to cite this work
```

## How to run (Kaggle)

Each notebook is a separate Kaggle notebook. To run one:
1. Import it (**File → Import Notebook**).
2. Attach the earlier notebooks it needs (**+ Add Input → Your Work → Notebooks**).
3. Click **Save Version → Save & Run All**.

Input files are found automatically wherever Kaggle mounts them.

| # | Notebook | Needs as input | Accelerator | Main outputs |
|---|---|---|---|---|
| 00 | 00-environment-versions | — (Internet on) | CPU | package versions |
| 01 | 01-download-eda | — (Internet on) | CPU | `sepsis_all.parquet`, cohort table |
| 02 | 02-preprocess | 01 | CPU | `arrays.npz`, `clean.parquet`, `stats.pkl`, `sepsis_utils.py` |
| 03 | 03-baselines | 02 | GPU | SIRS, LR, RF, XGB predictions |
| 04a | 04a-tune-lstm | 02 | GPU | `best_hp.json` |
| 04b | 04b-final-neural | 02, 04a | GPU (T4 ×2) | GRU and LSTM models and predictions (3 horizons × 5 seeds) |
| 04c | 04c-ablations | 02, 04a | GPU | ablation and sensitivity predictions |
| 05 | 05-evaluation | 03, 04b, 04c, 13 | CPU | metrics (with TP/FP/FN/TN and accuracy), confusion counts, significance tables |
| 06 | 06-robustness | 02, 03, 04a, 04b | GPU or CPU | degradation table |
| 07 | 07-explain | 02, 04a, 04b | CPU (Internet on) | deletion test, attribution shares |
| 08 | 08-onnx-benchmark | 04a, 04b | CPU (Internet on) | `m7.onnx`, `m7_int8.onnx`, latency |
| 09 | 09-figures | 02, 03, 04a, 04b, 06 | CPU (Internet on) | ROC/PR curves (thesis Figure 4.4), calibration, degradation and IG heatmap figures |
| 10 | 10-extra-checks | 02, 03, 04b, 08 | CPU (Internet on) | onset check, operating points, INT8 accuracy |
| 11 | 11-tune-comparators | 02, 04a | GPU | grid search for M5 and M6, `tuned_test_results.csv` |
| 12 | 12-reverse-check | 01, 02, 04a | GPU | develop on B, test on A, `reverse_summary.csv` |
| 13 | 13-pattern-only | 02, 04a | GPU | masks and Δt only model, `pattern_only_summary.csv`, predictions for 05 |
| 14 | 14-chapter4-figures | 02, 04b, 05 | CPU | thesis Figures 4.1–4.3 (class distribution, M7 learning curves from the 04b log, confusion matrix); no training |

## Results files and where they appear in the thesis

| File | What it holds | Where it is used in the thesis |
|---|---|---|
| `results/tables/metrics_mean_sd.csv` | Mean and SD over 5 seeds of every metric, by model, horizon and test set | Chapter 4: Tables 4.1 and 4.2 and the results text |
| `results/tables/significance_tests.csv` | DeLong and patient-level bootstrap tests with Holm adjustment | Chapter 4: statistical significance testing |
| `results/tables/operating_points_70_80_90.csv` | Sensitivity, specificity, PPV and alarms per patient-day at 70/80/90% sensitivity | Chapter 4: domain interpretation (alarm burden) |
| `results/tables/confusion_counts.csv` | Mean and SD over 5 seeds of TP, FP, FN and TN at the 80%-sensitivity threshold | Chapter 4: confusion matrix analysis (Figure 4.3) |
| `results/tables/class_counts_H6.csv` | Positive and negative patient-hours per split at 6 hours | Chapter 4: Figure 4.1 |
| `results/tables/m7_epoch_log_H6.csv` | Validation AUPRC per epoch for M7 (6 hours, 5 seeds), from the 04b log | Chapter 4: Figure 4.2 |
| `results/tables/int8_accuracy.json` | Accuracy of the 8-bit ONNX model against the full-precision model | Chapter 4: deployment check |
| `results/tables/change_in_F1.csv` | F1 at hospital A and B and the change, by model and horizon | Chapter 4: change in F1 between hospitals |
| `results/tables/pattern_only_summary.csv` | AUROC and AUPRC of the masks-and-Δt-only model (mean and SD over 5 seeds) | Chapter 4: explanation analysis (pattern-only model) |
| `results/tables/cleaning_counts.csv` | Recorded values and out-of-range values set to missing, per vital sign (notebook 02) | Chapter 3: data cleaning (1,927 of 8,337,927 values) |
| `results/tables/tuning_grid_M7_H6.csv`, `best_hp.json` | Validation AUPRC of the 12 LSTM settings and the chosen one (notebook 04a) | Chapter 3: hyperparameter tuning |
| `results/tables/robustness_degradation_H6.csv` | AUROC under dropout, gaps and noise, mean and SD over 5 seeds (notebook 06) | Chapter 4: robustness (Figure 4.6) |
| `results/tables/faithfulness_deletion_test_H6.json` | Deletion test (top-k vs random, Wilcoxon p) and value share of attribution (notebook 07) | Chapter 4: explanation faithfulness |
| `results/tables/onnx_benchmark.csv` | ONNX model size and single-thread latency, FP32 and INT8 (notebook 08) | Chapter 4: deployment check |
| `results/tables/tuned_comparators_H6.csv` | M5 and M6 with their own tuned settings (notebook 11) | Chapter 4: sensitivity of the comparison to tuning |
| `results/tables/reverse_transfer_H6.csv` | Develop on B, test on A, with the AUROC drop (notebook 12) | Chapter 4: reverse transfer check |
| `results/tables/onset_check_20_patients.csv` | Onset recovery checked on 20 de-identified PhysioNet patients | Chapter 3: label construction |
| `results/figures/Fig4_*` from notebook 14 | Class distribution, M7 learning curves, confusion matrix | Chapter 4: Figures 4.1, 4.2 and 4.3 |
| `results/figures/*.png` from notebook 09 | ROC/PR, calibration, degradation, IG heatmaps | Thesis Figures 4.4 (`Fig4_1_ROC_PR_H6.png`), 4.5 (`Fig4_2_calibration_M7_H6.png`), 4.6 (`Fig4_3_degradation_H6.png`) and 4.7 (`Fig4_4_IG_heatmaps_M7_H6.png`). File names follow notebook 09, not the thesis figure numbers |

The thesis figures 2.1, 2.2 and 3.1 are hand-drawn diagrams and are not stored here.

The six files in the rows above, from notebooks 04a, 06, 07, 08, 11 and 12, were copied from the printed output saved in each notebook's Kaggle run, because those runs printed the results rather than saving them as files. Re-running the notebook prints the same values.

## Reproducibility

- **Fixed seeds:** split `random_state = 42`; neural-network seeds 0–4; degradation seeds 0–4.
- **Environment:** Kaggle image pinned to 18 November 2026 (**Settings → Environment → Pin to original environment**). GPU results can still differ in the last decimal place between runs.
- **Notebook 05:** leave `USE_MY_OLD_VERSIONS = False`.

## Licence

- **Code:** MIT (see `LICENSE`).
- **Data:** not included; PhysioNet CC BY 4.0.
- **Use:** research prototype only, **not for clinical use**.
