# Sensitivity analysis of completed particle classifiers

This analysis reuses saved held-out predictions and metrics. It does not retrain a model. All methods within each cohort are compared on the same labeled particles. The 95% intervals use 2,000 paired bootstrap resamples of whole voxel-geometry groups within each true class (seed 20261029), retaining original class proportions. The original test has 414 distinct geometries among 1,200 samples; the boundary set has only 38 among 800. This accounts for dependence among exact repeated geometries, but not similarities between different geometries, variation across training seeds, or real-world materials. Intervals can collapse to 100% when all observed predictions are correct; that is not proof of zero population error. The comparisons are exploratory and unadjusted for multiple comparisons.

## Main observations

- On the original 1,200-particle test, Random Forest scores 100.00% and several deep runs are at or near 100%. This split has exact geometry overlap with training for 916 test particles, so these scores do not establish generalisation to new geometries.
- On the 800-particle elongated/platy boundary set, the validation-tuned rule scores 100.00%, Random Forest 80.12%, and the strongest completed deep run, PointNet++ with 2,048 points and no extra training rotations, 87.88%.
- PointNet++ with 2,048 points changes from 62.62% to 87.88% boundary accuracy when comparing separately trained runs with and without extra rotation augmentation. This is an observed ablation difference, not proof that rotations cause the change in every training run.
- Increasing the point count does not improve every boundary result. See `density_and_rotation.csv` and `point_count_sensitivity.png`. Fresh-rotation checks use the saved per-sample rotated predictions and include paired geometry-bootstrap intervals and prediction-change rates. Only one fixed fresh-rotation draw per particle is available. The density and augmentation comparisons use separately trained models with one training seed; they are not repeated-run causal estimates.
- The classical geometry-grouped run reports 100% Random Forest accuracy, 96.28% fixed-rule accuracy, and 68.34% tuned-rule accuracy on its own grouped test set. The deep geometry-grouped runs were stopped before evaluation; therefore, no all-model ranking on unseen exact voxel geometries is available.

## How to choose a model

For a simple model to demonstrate on this synthetic dataset, Random Forest is the strongest fully evaluated learned baseline: it reaches 100% on both the original and classical geometry-grouped test sets. For the constructed elongated/platy boundary set, the validation-tuned rule is best at 100%; among completed point-cloud networks, PointNet++ at 2,048 points without extra training rotations is best at 87.88%. These are different criteria, so there is no defensible single overall winner. The dataset generator and shape descriptors are closely related, and no real-particle test has been performed.

## Threshold sensitivity

`validation_threshold_profile.csv` records, for each PCA ratio cutoff, the best sphericity cutoff and its validation score from the existing validation-only grid. Thresholds were never chosen using the test or boundary labels. The fixed/tuned and grouped comparisons demonstrate sensitivity to this choice; the profile must not be interpreted as independent test evidence.

## Class sensitivity

`per_class_sensitivity.csv` reports sensitivity (recall = TP / (TP + FN)) and one-versus-rest specificity for each true class in each cohort. This use of sensitivity is distinct from the robustness analyses above. Each cohort is class-balanced, so its mean recall over present true classes equals its accuracy. Boundary sensitivity cannot describe spherical or angular true particles because neither is present in that cohort.

## Streamlit demonstration

`app.py` loads completed deep checkpoints and shows a predicted class, softmax score, 3D point-cloud view, and saved test/boundary metrics. A built-in labeled example can demonstrate one correct or incorrect prediction. An uploaded example with an optional user-supplied label is a demonstration only; it is not a new accuracy result or independent validation. The app does not display the classical Random Forest or tuned-rule model.

## Reproduction

Run `.venv/bin/python src/sensitivity_analysis.py` from the project root. Inputs are `results/classical/*predictions.csv`, each completed deep run's prediction CSV and metrics JSON, and `results/classical_grouped/metrics.json`. Outputs are the CSVs and PNGs in this folder.
