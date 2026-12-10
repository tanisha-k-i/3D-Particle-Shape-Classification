"""Summarise completed model sensitivity runs from saved, held-out predictions.

This script performs no training and never uses boundary labels to select weights.
It writes reproducible tables and figures to results/sensitivity_analysis/.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "sensitivity_analysis"
DEEP_RUNS = [
    f"{family}_{points}_{rotation}"
    for family in ("pointnet", "pointnetpp")
    for points, rotation in ((512, "rotation"), (1024, "rotation"),
                             (2048, "rotation"), (2048, "no_rotation"))
]
CLASSICAL = ("threshold_fixed", "threshold_tuned", "random_forest")
COHORTS = ("clean_test", "boundary")
SEED = 20261029
BOOTSTRAPS = 2000


def load_predictions():
    frames = {}
    for cohort in COHORTS:
        classical = pd.read_csv(RESULTS / "classical" / f"{cohort}_predictions.csv")
        if classical.sample_id.duplicated().any():
            raise ValueError(f"Duplicate classical sample IDs in {cohort}")
        table = classical.set_index("sample_id")[["class", "geometry_hash", *CLASSICAL]].copy()
        for run in DEEP_RUNS:
            file = RESULTS / run / f"{cohort}_predictions.csv"
            deep = pd.read_csv(file).set_index("sample_id")
            if deep.index.has_duplicates or set(deep.index) != set(table.index):
                raise ValueError(f"Samples do not align: {file}")
            deep = deep.loc[table.index]
            if not np.array_equal(deep["class"].to_numpy(), table["class"].to_numpy()):
                raise ValueError(f"Labels do not align: {file}")
            table[run] = deep["deep_prediction"]
            table[run + "__rotated"] = deep["rotated_prediction"]
        frames[cohort] = table
    return frames


def stratified_bootstrap_accuracy(frame, methods):
    """Resample whole geometries within each class, using paired model outputs.

    Each replicate keeps original class proportions. Exact duplicate geometries
    remain together, rather than being treated as independent observations.
    """
    rng = np.random.default_rng(SEED)
    truth = frame["class"].to_numpy()
    correct = np.column_stack([frame[m].to_numpy() == truth for m in methods])
    groups = []
    for label in sorted(set(truth)):
        subset = frame[frame["class"] == label]
        clusters = [frame.index.get_indexer(g.index) for _, g in subset.groupby("geometry_hash")]
        counts = np.array([len(g) for g in clusters])
        totals = np.array([correct[g].sum(axis=0) for g in clusters])
        groups.append((len(subset) / len(frame), counts, totals))
    estimates = np.empty((BOOTSTRAPS, len(methods)))
    for iteration in range(BOOTSTRAPS):
        value = np.zeros(len(methods))
        for weight, counts, totals in groups:
            sampled = rng.integers(0, len(counts), len(counts))
            value += weight * totals[sampled].sum(axis=0) / counts[sampled].sum()
        estimates[iteration] = value
    return estimates


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames = load_predictions()
    methods = [*CLASSICAL, *DEEP_RUNS]
    bootstrap_methods = [*methods, *(run + "__rotated" for run in DEEP_RUNS)]
    rows = []
    class_rows = []
    bootstrap = {}
    for cohort, frame in frames.items():
        bootstrap[cohort] = stratified_bootstrap_accuracy(frame, bootstrap_methods)
        truth = frame["class"].to_numpy()
        for index, method in enumerate(methods):
            predicted = frame[method].to_numpy()
            stored = json.loads((RESULTS / ("classical" if method in CLASSICAL else method) / "metrics.json").read_text())[cohort]
            if method in CLASSICAL:
                stored = stored[method]
            if not np.isclose(np.mean(predicted == truth), stored["accuracy"]):
                raise ValueError(f"Predictions and accuracy metrics disagree: {cohort}, {method}")
            for label in sorted(set(truth)):
                true_positive = int(((truth == label) & (predicted == label)).sum())
                false_negative = int(((truth == label) & (predicted != label)).sum())
                false_positive = int(((truth != label) & (predicted == label)).sum())
                true_negative = int(((truth != label) & (predicted != label)).sum())
                class_rows.append({"cohort": cohort, "method": method, "class": label,
                    "true_positive": true_positive, "false_negative": false_negative,
                    "false_positive": false_positive, "true_negative": true_negative,
                    "sensitivity_recall": true_positive / (true_positive + false_negative),
                    "specificity": true_negative / (true_negative + false_positive)})
            lo, hi = np.quantile(bootstrap[cohort][:, index], [0.025, 0.975])
            rows.append({
                "cohort": cohort, "method": method, "n": len(frame),
                "distinct_geometries": frame.geometry_hash.nunique(),
                "correct": int((predicted == truth).sum()),
                "accuracy": float(np.mean(predicted == truth)),
                "accuracy_bootstrap_lo": float(lo), "accuracy_bootstrap_hi": float(hi),
                "present_class_macro_f1": float(f1_score(truth, predicted,
                    labels=sorted(set(truth)), average="macro", zero_division=0)),
                "note": "Four true classes" if cohort == "clean_test"
                        else "Only elongated and platy true classes",
            })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / "accuracy_and_uncertainty.csv", index=False)
    pd.DataFrame(class_rows).to_csv(OUTPUT / "per_class_sensitivity.csv", index=False)
    (OUTPUT / "analysis_protocol.json").write_text(json.dumps({
        "bootstrap_seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
        "interval": "2.5th and 97.5th percentiles of paired geometry-cluster bootstrap estimates",
        "stratification": "True class; original class proportions retained",
        "unit_of_resampling": "Exact voxel geometry_hash",
        "cohorts": {name: {"samples": len(frame), "distinct_geometries": frame.geometry_hash.nunique()}
                    for name, frame in frames.items()},
        "deep_runs": DEEP_RUNS, "new_training_performed": False,
        "input_metrics_consistent_with_predictions": True,
        "multiple_comparison_adjustment": False,
        "limitations": ["One training seed per configuration", "One fresh rotation per particle",
                        "No completed deep geometry-grouped evaluations", "No real-particle validation"],
    }, indent=2) + "\n")

    ablations = []
    for run in DEEP_RUNS:
        metrics = json.loads((RESULTS / run / "metrics.json").read_text())
        for cohort in COHORTS:
            base = metrics[cohort]
            rotated = frames[cohort][run + "__rotated"]
            observed_rotation_accuracy = float((rotated == frames[cohort]["class"]).mean())
            if not np.isclose(observed_rotation_accuracy, base["fresh_rotation"]["accuracy"]):
                raise ValueError(f"Fresh-rotation metrics differ from saved predictions: {run}")
            delta = (bootstrap[cohort][:, bootstrap_methods.index(run + "__rotated")]
                     - bootstrap[cohort][:, bootstrap_methods.index(run)])
            lo, hi = np.quantile(delta, [0.025, 0.975])
            ablations.append({
                "family": "PointNet++" if run.startswith("pointnetpp") else "PointNet",
                "run": run, "points": int(run.split("_")[1]),
                "training_rotation": not run.endswith("no_rotation"),
                "cohort": cohort, "accuracy": base["accuracy"],
                "fresh_rotation_accuracy": base["fresh_rotation"]["accuracy"],
                "fresh_rotation_delta_pp": 100 * (base["fresh_rotation"]["accuracy"] - base["accuracy"]),
                "fresh_rotation_delta_lo_pp": 100 * lo,
                "fresh_rotation_delta_hi_pp": 100 * hi,
                "prediction_changed_fraction": float((rotated != frames[cohort][run]).mean()),
            })
    ablations = pd.DataFrame(ablations)
    ablations.to_csv(OUTPUT / "density_and_rotation.csv", index=False)

    paired = []
    comparisons = [
        ("pointnetpp_2048_no_rotation", "pointnetpp_2048_rotation"),
        ("pointnetpp_2048_no_rotation", "pointnetpp_1024_rotation"),
        ("pointnetpp_2048_no_rotation", "random_forest"),
        ("threshold_tuned", "pointnetpp_2048_no_rotation"),
    ]
    for cohort in COHORTS:
        for first, second in comparisons:
            differences = bootstrap[cohort][:, methods.index(first)] - bootstrap[cohort][:, methods.index(second)]
            row_first = summary[(summary.cohort == cohort) & (summary.method == first)].iloc[0]
            row_second = summary[(summary.cohort == cohort) & (summary.method == second)].iloc[0]
            lo, hi = np.quantile(differences, [0.025, 0.975])
            paired.append({"cohort": cohort, "first": first, "second": second,
                "accuracy_difference_pp": 100 * (row_first.accuracy - row_second.accuracy),
                "paired_bootstrap_lo_pp": 100 * lo,
                "paired_bootstrap_hi_pp": 100 * hi})
    paired = pd.DataFrame(paired)
    paired.to_csv(OUTPUT / "paired_differences.csv", index=False)

    profiles = []
    for protocol in ("classical", "classical_grouped"):
        sweep = pd.read_csv(RESULTS / protocol / "threshold_sweep.csv")
        profile = sweep.sort_values("validation_macro_f1", ascending=False).drop_duplicates("ratio_threshold")
        profile = profile.sort_values("ratio_threshold").assign(protocol=protocol)
        profiles.append(profile)
    pd.concat(profiles).to_csv(OUTPUT / "validation_threshold_profile.csv", index=False)
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for profile in profiles:
        protocol = profile.protocol.iloc[0]
        axis.plot(profile.ratio_threshold, profile.validation_macro_f1, "o-",
                  label="Original validation" if protocol == "classical" else "Grouped validation")
    axis.set(xlabel="Shared elongation / flatness cutoff", ylabel="Validation macro F1",
             title="Sensitivity of the rule to its ratio cutoff")
    axis.legend()
    axis.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_threshold_sensitivity.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    shown = ["threshold_fixed", "threshold_tuned", "random_forest",
             "pointnet_2048_rotation", "pointnetpp_2048_rotation",
             "pointnetpp_2048_no_rotation"]
    labels = ["Fixed rule", "Tuned rule", "Random Forest", "PointNet 2048",
              "PointNet++ 2048", "PointNet++ 2048, no extra rotations"]
    for axis, cohort, title in zip(axes, COHORTS, ("Original test", "Boundary set")):
        chosen = summary[(summary.cohort == cohort)].set_index("method").loc[shown]
        values = 100 * chosen.accuracy.to_numpy()
        axis.barh(labels, values, color=["#6f8ba6"] * 3 + ["#49a89c"] * 3)
        for y, value in enumerate(values):
            axis.text(min(value + 1, 100.5), y, f"{value:.2f}%", va="center", fontsize=9)
        axis.set(xlim=(0, 111), title=title, xlabel="Accuracy (%)")
        axis.grid(axis="x", alpha=.15)
        axis.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.suptitle("Model ranking changes with the evaluation set")
    fig.tight_layout()
    fig.savefig(OUTPUT / "cohort_sensitivity.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for axis, family in zip(axes, ("PointNet", "PointNet++")):
        for cohort, color in (("clean_test", "#31688e"), ("boundary", "#c25a42")):
            subset = ablations[(ablations.family == family) &
                               (ablations.training_rotation) & (ablations.cohort == cohort)]
            axis.plot(subset.points, 100 * subset.accuracy, "o-", label=cohort.replace("_", " "), color=color)
        axis.set(xlabel="Input points", ylabel="Accuracy (%)", title=family,
                 xticks=[512, 1024, 2048], ylim=(45, 103))
        axis.grid(alpha=.2)
        axis.legend()
    fig.suptitle("Sensitivity to point count (separately trained models)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "point_count_sensitivity.png", dpi=170)
    plt.close(fig)

    def accuracy(cohort, method):
        return 100 * summary[(summary.cohort == cohort) & (summary.method == method)].iloc[0].accuracy
    lines = [
        "# Sensitivity analysis of completed particle classifiers", "",
        "This analysis reuses saved held-out predictions and metrics. It does not retrain a model. All methods within each cohort are compared on the same labeled particles. The 95% intervals use 2,000 paired bootstrap resamples of whole voxel-geometry groups within each true class (seed 20261029), retaining original class proportions. The original test has 414 distinct geometries among 1,200 samples; the boundary set has only 38 among 800. This accounts for dependence among exact repeated geometries, but not similarities between different geometries, variation across training seeds, or real-world materials. Intervals can collapse to 100% when all observed predictions are correct; that is not proof of zero population error. The comparisons are exploratory and unadjusted for multiple comparisons.", "",
        "## Main observations", "",
        f"- On the original 1,200-particle test, Random Forest scores {accuracy('clean_test','random_forest'):.2f}% and several deep runs are at or near 100%. This split has exact geometry overlap with training for 916 test particles, so these scores do not establish generalisation to new geometries.",
        f"- On the 800-particle elongated/platy boundary set, the validation-tuned rule scores {accuracy('boundary','threshold_tuned'):.2f}%, Random Forest {accuracy('boundary','random_forest'):.2f}%, and the strongest completed deep run, PointNet++ with 2,048 points and no extra training rotations, {accuracy('boundary','pointnetpp_2048_no_rotation'):.2f}%.",
        f"- PointNet++ with 2,048 points changes from {accuracy('boundary','pointnetpp_2048_rotation'):.2f}% to {accuracy('boundary','pointnetpp_2048_no_rotation'):.2f}% boundary accuracy when comparing separately trained runs with and without extra rotation augmentation. This is an observed ablation difference, not proof that rotations cause the change in every training run.",
        "- Increasing the point count does not improve every boundary result. See `density_and_rotation.csv` and `point_count_sensitivity.png`. Fresh-rotation checks use the saved per-sample rotated predictions and include paired geometry-bootstrap intervals and prediction-change rates. Only one fixed fresh-rotation draw per particle is available. The density and augmentation comparisons use separately trained models with one training seed; they are not repeated-run causal estimates.",
        "- The classical geometry-grouped run reports 100% Random Forest accuracy, 96.28% fixed-rule accuracy, and 68.34% tuned-rule accuracy on its own grouped test set. The deep geometry-grouped runs were stopped before evaluation; therefore, no all-model ranking on unseen exact voxel geometries is available.",
        "", "## How to choose a model", "",
        "For a simple model to demonstrate on this synthetic dataset, Random Forest is the strongest fully evaluated learned baseline: it reaches 100% on both the original and classical geometry-grouped test sets. For the constructed elongated/platy boundary set, the validation-tuned rule is best at 100%; among completed point-cloud networks, PointNet++ at 2,048 points without extra training rotations is best at 87.88%. These are different criteria, so there is no defensible single overall winner. The dataset generator and shape descriptors are closely related, and no real-particle test has been performed.",
        "", "## Threshold sensitivity", "",
        "`validation_threshold_profile.csv` records, for each PCA ratio cutoff, the best sphericity cutoff and its validation score from the existing validation-only grid. Thresholds were never chosen using the test or boundary labels. The fixed/tuned and grouped comparisons demonstrate sensitivity to this choice; the profile must not be interpreted as independent test evidence.",
        "", "## Class sensitivity", "",
        "`per_class_sensitivity.csv` reports sensitivity (recall = TP / (TP + FN)) and one-versus-rest specificity for each true class in each cohort. This use of sensitivity is distinct from the robustness analyses above. Each cohort is class-balanced, so its mean recall over present true classes equals its accuracy. Boundary sensitivity cannot describe spherical or angular true particles because neither is present in that cohort.",
        "", "## Streamlit demonstration", "",
        "`app.py` loads completed deep checkpoints and shows a predicted class, softmax score, 3D point-cloud view, and saved test/boundary metrics. A built-in labeled example can demonstrate one correct or incorrect prediction. An uploaded example with an optional user-supplied label is a demonstration only; it is not a new accuracy result or independent validation. The app does not display the classical Random Forest or tuned-rule model.",
        "", "## Reproduction", "",
        "Run `.venv/bin/python src/sensitivity_analysis.py` from the project root. Inputs are `results/classical/*predictions.csv`, each completed deep run's prediction CSV and metrics JSON, and `results/classical_grouped/metrics.json`. Outputs are the CSVs and PNGs in this folder.",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote sensitivity analysis to {OUTPUT}")


if __name__ == "__main__":
    main()
