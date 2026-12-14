# saprolegnia-infection-ml-2025

**Data and machine learning models for a Random Forest model predicting *Saprolegnia* infection from water-quality features.**
---

<img width="904" height="789" alt="SapproGithubFigure" src="https://github.com/user-attachments/assets/6fba9cee-27e1-4b9a-af5c-13100820b171" />


## Repository structure

### **Data**

- **`WaterAnalysisRawData.csv`**  
  Contains 10-minute interval water-quality data collected from the surface and bottom layers of the Enonkoski fish farm between March 2024 and August 2025. Parameters include temperature, pH, pH-mV, dissolved oxygen, UV254 (filtered and total), nitrate (NO₃eq, NO₃_Neq), and turbidity.

- **`WaterAnalysisAggregatedData.csv`**  
  Provides daily means of all features from `WaterAnalysisRawData.csv`, except for bottom turbidity. Bottom turbidity shows statistically significant circadian variation and was therefore divided into morning, afternoon, evening, and night means. Missing daily values from incomplete day bins were imputed using a multivariate iterative imputer. *Script used:* `aggregate-water-features-daily.py`

- **`SaprolengiaInfections24_25.csv`**  
  Contains timestamped data on fish removal due to extensive *Saprolegnia* mould infection or mortality caused by *Saprolegnia*. Columns include fish species, explanation (“saprolengia” or “other” for working days when no *Saprolegnia* was visible), total fish per pool, number of fish removed due to *Saprolegnia*, pool volume, and timestamp.

- **`SaprolegniaInfection_LabeledData_2025.csv`**  
  Combines feature data from `WaterAnalysisAggregatedData.csv` with daily infection density (visibly infected fish per pool volume) estimated under a walk-forward, causal scheme using a two-part hurdle Generalised Additive Model (GAM) derived from `SaprolengiaInfections24_25.csv`. *Script used:* `walkforward_hurdleGAM_label_estimation.py`

- **`topK_global_majority_K50.csv`**  
  Lists the 50 most predictive lagged, rolling mean, and standard deviation features selected using `evaluate_topk_temporal_features.py`.

- **`TestData.csv`**  
  Contains water-quality data from September–October 2025, which were not used in the development of the Random Forest model.

- **`NewInfectionDensity.csv`**  
  Provides infection density data from September–October 2025, not used during model development.

---

### **Scripts**

- **`01_forward_gam.py`**  
  Estimates daily infection occurrence probabilities and densities using a
  walk-forward hurdle generalized additive model (GAM). Only preceding
  fish-removal records are used to estimate each day's outcome.

- **`02_prepare_daily_data.py`**  
  Aggregates raw water-quality measurements into daily predictors and
  combines them with observed and GAM-estimated infection outcomes.
  Missing water values are retained for subsequent training-fold imputation.

- **`03_compare_models.py`**  
  Compares Random Forest, LightGBM and XGBoost using nested chronological
  cross-validation. Performs feature ranking, feature selection and
  hyperparameter optimization. Generates Supplementary Figures S1–S4.

- **`04_weighted_rf_cv.py`**  
  Performs nested chronological cross-validation of the Random Forest
  models using observed-only and combined outcomes. Generates out-of-fold
  predictions, performance metrics and fold-specific feature selections.

- **`05_weighted_rf_holdout.py`**  
  Trains and calibrates the final Random Forest models and evaluates their
  performance on the September–October 2025 temporal holdout dataset.
  Includes seasonal and constant-probability baselines.

- **`06_interpret_rf.py`**  
  Evaluates predictor importance using SHapley Additive exPlanations
  (SHAP) and 14-day block permutation importance. Generates SHAP
  beeswarm plots, dependence plots and permutation importance figures
  for both uncalibrated Random Forest models.

- **`07_validation_holdout.py`**  
  Summarizes validation performance and generates Figure 3, including
  classification threshold curves, confusion matrices and temporal
  holdout predictions for both outcome analyses.

---

### Software and dependencies

The analyses were developed using Python 3.11.9.
The Python package versions are specified in `requirements.txt`.

The repository includes a GitHub Codespaces configuration in
`.devcontainer/devcontainer.json`.

### Execution order

Run the scripts from the repository root in numerical order.

All intermediate datasets, fitted models, performance tables and figures
are generated automatically. Existing output files are overwritten when
the corresponding scripts are rerun.

---
### Contact

This repository is maintained by Jaana Jurvansuu, PhD, Adjunct Professor, AIvoa — Applied AI and Modelling for Biological Sciences.  

For collaboration or implementation enquiries, please connect via [LinkedIn](https://www.linkedin.com/in/jaanajurvansuu/).

### **Note**

The original scripts were generated with assistance from ChatGPT (OpenAI) and has been subsequently reviewed, modified, and tested by the repository author.
