# Gradient-Boosted ICU Mortality Prediction vs APACHE IV

Code and aggregate results for the paper **"Gradient-Boosted ICU Mortality Prediction Versus APACHE IV:
Age-Stratified Performance, Calibration, and Generalization to Unseen Hospitals"** ([authors / venue to be added]).

We train an unweighted LightGBM model on first-24-hour ICU data (WiDS Datathon 2020, 91,713 stays from
147 hospitals, 8.6% in-hospital mortality) and evaluate it with out-of-fold predictions under two schemes:
stratified random 5-fold CV, and hospital-grouped 5-fold CV where no test hospital appears in training.

## Headline results

| Quantity | Result |
|---|---|
| AUROC, random 5-fold | 0.9059 +/- 0.0008 |
| AUROC, hospital-held-out 5-fold | 0.9049 +/- 0.0045 |
| Random minus hospital AUROC (hospital-cluster bootstrap) | 0.0009 (95% CI -0.0000 to 0.0020) |
| Model minus APACHE IV AUROC, 81,395 stays with an APACHE IV probability (hospital-held-out) | +0.043 (95% CI 0.040 to 0.047) |
| Pooled calibration slope, hospital-held-out | 0.989 |

All numbers are out-of-fold. Full tables are in `results/`; subgroup, age-band, calibration and recalibration
analyses are described in the paper.

## Repository layout

```
icu_study_part2.py        main analysis script (CV, APACHE IV comparison, subgroups, calibration, SHAP)
notebooks/                add your first Colab notebook here (preprocessing, baselines, class-weighting ablation)
results/                  aggregate result tables and figures only (no patient-level data)
requirements.txt
.gitignore                blocks the raw data and record-level predictions from being committed
```

## Data access (data are NOT included)

The data are the WiDS Datathon 2020 ICU mortality release derived from the GOSSIS initiative. It was
distributed through the competition on Kaggle and is listed as a restricted-access PhysioNet resource:

> M. Lee, J. Raffa, M. Ghassemi, T. Pollard, S. Kalanidhi, O. Badawi, K. Matthys, and L. A. Celi,
> "WiDS (Women in Data Science) Datathon 2020: ICU Mortality Prediction (version 1.0.0)," PhysioNet, 2020,
> doi: 10.13026/vc0e-th79.

Obtain the labeled file `training_v2.csv` yourself and follow the terms that apply to the copy you use.
Do not commit the data, or any file with one row per patient (for example out-of-fold predictions), to this
repository. `.gitignore` is set up to prevent this.

## How to run (Google Colab, free tier is enough)

1. Open a new Colab notebook and upload `training_v2.csv` and `icu_study_part2.py` to `/content`.
2. Run one cell:
   ```python
   %run /content/icu_study_part2.py
   ```
3. Runtime is roughly 15-25 minutes. Outputs are written to `/content/results_v2` and zipped to
   `/content/icu_study_results_v2.zip` (the script tries to download it automatically).

Missing packages are installed by the script. To run locally, use `pip install -r requirements.txt`
and set `DATA_PATH` and `OUT_DIR`.

### Options (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `DATA_PATH` | auto-search for `training_v2.csv` | path to the labeled CSV |
| `OUT_DIR` | `/content/results_v2` | where outputs are written |
| `SEED` | 42 | random seed for folds, early-stopping split, bootstraps |
| `N_BOOT` | 500 | patient-level bootstrap resamples (subgroups, age bands) |
| `N_BOOT_GAP` | 300 | hospital-cluster bootstrap resamples (split gap, APACHE IV, missingness) |
| `MAX_TREES` | 1000 | maximum LightGBM trees (early stopping at 50 rounds) |
| `N_SHAP` | 5000 | rows used for the SHAP summary |
| `USE_PROTECTED` | 1 | set to 0 to drop gender and ethnicity from the model features |

Example: `USE_PROTECTED=0 OUT_DIR=/content/results_noprotected python icu_study_part2.py`

## What the script produces

| File | Contents |
|---|---|
| `table1_cv_summary.csv`, `cv_per_fold_metrics.csv` | per-fold and pooled AUROC, AUPRC, Brier, slope, intercept, ECE for random, hospital, and hospital + missingness indicators |
| `gap_and_missingness_tests.csv` | random-vs-hospital gap and missingness-indicator effect, hospital-cluster bootstrap |
| `apache_comparison_overall.csv`, `apache_delta_by_age_band.csv` | model vs APACHE IV on identical rows, overall and by age band |
| `subgroup_metrics_{random,hospital}_split.csv` | gender, ethnicity, and age subgroups with bootstrap CIs and Holm-adjusted calibration tests |
| `recalibration_tests_hospital_split.csv` | global vs group-specific recalibration, change in Brier score |
| `shap_top15_mean_abs.csv`, `shap_summary_unweighted.png` | SHAP importance |
| `calibration_*.png`, `delta_auroc_vs_apache_by_age_band.png` | figures |
| `oof_predictions.csv` | record-level predictions: **generated locally, never commit** |
| `run_info.txt` | seed, split definitions, package versions |

## Method notes

- **Evaluation:** every metric is computed on out-of-fold predictions. Hospital-held-out uses
  `GroupKFold(5)` on `hospital_id`.
- **Features:** 179 features after removing identifiers and the two APACHE IV probability columns,
  which are never used as inputs. APACHE IV is used only as a baseline, on the 88.7% of stays where it exists.
- **Diagnosis codes** are encoded as categorical, not numeric.
- **Class weighting:** the main model is unweighted. A weighted variant was run as an ablation
  (see the paper; this comparison is preliminary).
- **Uncertainty:** hospital-cluster bootstrap where hospitals are the unit of correlation; patient-level
  bootstrap for subgroups. Holm correction across subgroup calibration tests with n >= 500.

## Limitations

Single retrospective dataset; no temporal or fully external validation; gender and ethnicity are model inputs by
default; the APACHE IV comparison pits a fixed external score against a model trained on this cohort. See the
paper for details.

## Citation

[1] W. A. Knaus, E. A. Draper, D. P. Wagner, and J. E. Zimmerman, “APACHE II: A severity of disease classification system,” Crit. Care Med., vol. 13, no. 10, pp. 818–829, 1985.

[2] J. E. Zimmerman, A. A. Kramer, D. S. McNair, and F. M. Malila, “Acute Physiology and Chronic Health Evaluation (APACHE) IV: Hospital mortality assessment for today’s critically ill patients,” Crit. Care Med., vol. 34, no. 5, pp. 1297–1310, 2006.

[3] G. Ke et al., “LightGBM: A highly efficient gradient boosting decision tree,” in Proc. Adv. Neural Inf. Process. Syst., 2017.

[4] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Proc. Adv. Neural Inf. Process. Syst., 2017.

[5] M. W. Sjoding, R. P. Dickson, T. J. Iwashyna, S. E. Gay, and T. S. Valley, “Racial bias in pulse oximetry measurement,” N. Engl. J. Med., vol. 383, no. 25, pp. 2477–2478, 2020.

[6] Y. Kang et al., “A clinically practical and interpretable deep model for ICU mortality prediction with external validation,” in Proc. AMIA Annu. Symp., vol. 2020, pp. 629–637, 2021.

[7] A. I. Wong et al., “Analysis of discrepancies between pulse oximetry and arterial oxygen saturation measurements by race and ethnicity and association with organ dysfunction and mortality,” JAMA Netw. Open, vol. 4, no. 11, Art. no. e2131674, 2021, doi: 10.1001/jamanet workopen.2021.31674.

[8] A. Fawzy et al., “Racial and ethnic discrepancy in pulse oximetry and delayed identification of treatment eligibility among patients with COVID-19,” JAMA Intern. Med., vol. 182, no. 7, pp. 730–738, 2022, doi: 10.1001/jamainternmed.2022.1906.

[9] J. D. Raffa, A. E. W. Johnson, Z. O’Brien, T. J. Pollard, R. G. Mark, L. A. Celi, D. Pilcher, and O. Badawi, “The Global Open Source Severity of Illness Score (GOSSIS),” Crit. Care Med., vol. 50, no. 7, pp. 1040 1050, 2022, doi: 10.1097/CCM.0000000000005518.

[10] M. Lee, J. Raffa, M. Ghassemi, T. Pollard, S. Kalanidhi, O. Badawi, K. Matthys, and L. A. Celi, “WiDS (Women in Data Science) Datathon 2020: ICU Mortality Prediction (version 1.0.0),” PhysioNet, 2020, doi: 10.13026/vc0e-th79.

[11] “An explainable knowledge distillation method with XGBoost for ICU mortality prediction,” 2022. [Verify complete authors, journal, and DOI from PubMed before submission.]

[12] “Interpretable machine learning model for early prediction of 28-day mortality in ICU patients with sepsis-induced coagulopathy: Development and validation,” 2024. [Verify the complete bibliographic record before submission.]

[13] G. S. Collins et al., “TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods,” BMJ, vol. 385, Art. no. e078378, 2024, doi: 10.1136/bmj 2023-078378.

[14] “Explainable machine learning and online calculators to predict heart failure mortality in intensive care units,” ESC Heart Failure, vol. 12, no. 1, pp. 353–368, 2025. doi: 10.1002/ehf2.14805.

[15] “Explainable machine learning model for prediction of 28-day all-cause mortality in immunocompromised patients in the intensive care unit: A retrospective cohort study based on MIMIC-IV database,” 2025. [Verify full authors, journal, and DOI before submission.]

[16] P. Rockenschaub et al., “External validation of AI-based scoring systems in the ICU: A systematic review and meta-analysis,” BMC Med. Inform. Decis. Mak., 2025, doi: 10.1186/s12911-024-02830-7.

[17] “Mortality prediction performance under geographical, temporal, and COVID-19 pandemic dataset shift: External validation of the Global Open-Source Severity of Illness Score model,” Crit. Care Explor., vol. 7, no. 6, Art. no. e1275, 2025, doi: 10.1097/CCE.0000000000001275.

[18] K. G. M. Moons et al., “PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods,” BMJ, vol. 388, Art. no. e082505, 2025, doi: 10.1136/bmj-2024-082505.

[19] A. Dash et al., “Development and validation of a multivariable machine learning model for mortality prediction among intensive care unit patients,” Indian J. Crit. Care Med., vol. 30, no. 4, pp. 282–290, 2026, doi: 10.5005/jp-journals-10071-25157.

[20] Y. Zhang, X. Chen, X. Tian et al., “A multicenter machine learning model for predicting ICU mortality in mechanically ventilated patients: Development and external validation,” BMC Med. Inform. Decis. Mak., 2026, doi: 10.1186/s12911-026-03590-2.

[21] J. Allyn, M. Oliver, R. Cerveau, N. Allou, T. Barennes, and C. Ferdynus, “Multi-source data integration through pooling and transfer learning improves generalizability and specialization of deep learning models for ICU mortality and length of stay prediction: A four-database external validation study,” Crit. Care, vol. 30, Art. no. 364, 2026, doi: 10.1186/s13054-026-06034-5.

[22] A. Karim, J. Kim, and I. C. Jeong, “Interpretable machine learning for in-hospital mortality prediction in ICU patients using first-24-hour routine vital signs: A SHAP-based MIMIC-IV study,” Diagnostics, vol. 16, no. 18, Art. no. 2982, 2026, doi: 10.3390/diagnostics16182982.

[23] Z. Yan, X. Wang, X. Xu, Y. Guo, W. Chang, and J. He, “Deep learning based in-hospital mortality prediction using long-term sequential data in ICU patients: A multi-center validation study,” PeerJ, vol. 14, Art. no. e21631, 2026, doi: 10.7717/peerj.21631

## Contact

[Aishwarya KG, aishwaryakg04xb@gmail.com]
