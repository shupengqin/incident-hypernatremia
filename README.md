# Incident hypernatremia analysis scripts

The submission analysis asks whether routine clinical variables add discrimination beyond first-day serum sodium for a later in-ICU sodium of at least 150 mmol/L. The cohort is adults who are still in ICU at 24 hours, whose first-day sodium values stayed within 135–145 mmol/L, and who had another sodium measured in the ICU at 24–72 hours before discharge. Models are fit in MIMIC-IV version 3.1 and locked before scoring in eICU-CRD. SICdb version 1.0.8 is exploratory. eICU-CRD had already been examined under an earlier outcome, so that scoring is not an untouched confirmation.

Patient-level rows, the `screen` schema, and `sicdb_cohort.csv` are not in this repository. Run the scripts from this directory with `PGPASSWORD` set. The password is not stored in the scripts.

## Scripts for the current analysis

1. `finish_submission.py` defines the locked cohort SQL and the nested logistic models.
2. `patient_group_cv.py` runs patient-grouped cross-validation and the patient-cluster external intervals.
3. `m12_calib.py` adds patient-cluster calibration intervals for the two sodium-only models.
4. `nb_raw.py` prints the unrounded patient-cluster net-benefit percentiles.
5. `v5_extra.py` counts first-day chemistry sodium rows whose `storetime` is at or after 24 hours.
6. `v5_fix.py` refits the 22-hour laboratory window, with 24-hour urine kept in both databases and a repeat fit that drops urine, and computes the patient-cluster alert comparisons.
7. `sic_reconcile.py` separates the published 58 in-ICU SICdb events from the archived flag of 61, which also counts sodium charted after ICU discharge.
8. `sicdb_external.py` builds the SICdb cohort. `sic_k_audit.py` counts central-laboratory and blood-gas potassium.
9. `hyperosmolar_neuro_sensitivity.py` evaluates two-cohort exclusions of 0–24 h and 0–72 h hyperosmolar therapy (MIMIC-IV `inputevents`; eICU-CRD `infusiondrug` and `treatment`) and neurologic/non-neurologic admission subgroups with patient-cluster intervals.
10. `sci_figures.py` draws the submission figures.

## Earlier specification

The scripts below belong to the earlier analysis of detected sodium of at least 146 mmol/L. They are kept so that specification can be rerun. They do not define the submission models.

Scripts for a two-database analysis of detected sodium ≥146 mmol/L at 24–72 hours among adult ICU stays whose sodium stayed within 135–145 mmol/L for the first 24 hours and who had a repeat sodium measured.

MIMIC-IV version 3.1 is the development database. eICU-CRD is the external database. Software versions, database names, and model settings for that earlier run are in `VERSIONS.md`.

## What is not in this repository

PhysioNet data, extracted tables, and patient-level files are not included. Access to MIMIC-IV, eICU-CRD, and SICdb requires a PhysioNet credential and a data use agreement.

## Earlier scripts

Run them from this directory, with `PGPASSWORD` set, after the local `screen` schema tables exist.

1. `analysis.py` builds the analysis cohorts, fits logistic regression, random forest, XGBoost, and LightGBM, and writes the primary performance tables.
2. `make_figures.py` draws Figures 1 and 3.
3. `draw_figure2.py` draws Figure 2.
4. `operating_point.py` locks the development operating point and writes the corresponding external counts.
5. `reporting_checks.py` adds follow-up disposition, a sodium spline, hospital-cluster resampling, calibration, and a nested model-selection check.
6. `sensitivity_analyses.py` compares stays with and without a later sodium, applies inverse-probability weights, and calculates the development sample size.
7. `landmark_analyses.py` scores later windows after removing stays that are already high, and compares XGBoost with the last-plus-maximum sodium model and with a logistic model limited to predictors defined the same way in both databases.
8. `added_endpoints.py` fits the stricter sodium labels and the landmark cohorts.
9. `logistic_risk_groups.py` builds the exploratory logistic risk groups.
10. `same_predictor_comparison.py` compares XGBoost and logistic regression on the same predictors.
11. `sodium_update_checks.py` refits the locked model on one thread and compares the 36-hour sodium update with the other laboratory updates.
12. `two_sodium_groups.py` locks the two-sodium logistic tertiles, writes the integer lookup table, and scores sodium of at least 150 mmol/L after removing recorded hypertonic saline and mannitol.
13. `hypertonic_sensitivity.py` counts hypertonic saline and mannitol exposure in the outcome window and rescores the two-sodium model for sodium of at least 146 mmol/L.
14. `display_checks.py` reports why the external tertiles are unequal, the hospital observed-to-expected ratios for the two-sodium model, and the largest recalibration gap in the lookup table.
15. `locked_group_endpoints.py` applies the locked two-sodium groups, without refitting, to the first sodium after 24 hours and to sodium of at least 150 mmol/L, and compares the last sodium alone with both sodium values.

`make_figures.py` draws the two-sodium calibration curve in Figure 1C and the two-sodium risk groups in Figure 1D. `draw_figure2.py` compares those groups with the XGBoost groups.

Output files are written next to the scripts, under `F:\MIMIC\direction_screen\hypernatremia` in the current copies.
