# 3D Particle Shape Classification

Classify synthetic particles as spherical, angular, elongated or platy using
classical descriptors, Random Forest, PointNet and PointNet++.

## Current results

Read [the generated project report](docs/PROJECT_REPORT.md) and
[comparison CSV](results/comparison.csv). Only completed evaluations appear there.
Deep smoke runs are software checks, not scientific results.

**Dataset limitation:** 916 of the 1,200 original test particles share exact voxel
geometry with training. `data/splits/geometry_grouped.csv` is an additional split
with no exact geometry overlap among its main splits. Original files are retained.
The boundary set is independent of model fitting, but shares some geometries with
training. See `results/classical/geometry_overlap.json` for the audit.

## Setup

Python 3.12 is used in this workspace.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Classical pipeline

```bash
.venv/bin/python src/extract_descriptors.py
.venv/bin/python src/classical_experiments.py
.venv/bin/python src/geometry_split.py
.venv/bin/python src/classical_experiments.py --metadata data/splits/geometry_grouped.csv --output classical_grouped
.venv/bin/python src/build_report.py
```

Descriptors are measured from geometry, not copied from generator parameters.
Rule thresholds use validation only. Random Forest and its scaler fit training only.
Boundary data never selects weights, thresholds or training hyperparameters.
Descriptor CSVs cache completed rows. Remove a CSV deliberately before recomputing
descriptors after changing source geometry or extraction definitions.

## Verify implementations

```bash
.venv/bin/python src/verify_pipeline.py
```

Checks cover measured sphere geometry, deterministic validation selection,
rule class mapping, geometry separation, both networks' point-permutation
invariance, and finite forward/backward gradients.

## Full deep experiments

```bash
.venv/bin/python -u src/run_experiments.py
```

This runs two main 2,048-point models, four density variants (512/1,024 points),
two variants without extra rotation augmentation and two main models using the
additional geometry-grouped split. Each allows up to 150 epochs with validation
early stopping. Full experiments can take many hours on a laptop. Automatic
device selection prefers CUDA, then Apple MPS, then CPU.

To run just the two original-split main models:

```bash
.venv/bin/python -u src/run_experiments.py --main-only
```

The runner records `results/suite_status.json`. It skips completed training and
evaluations. Restarting the same command resumes unfinished training from its
last saved epoch, including optimizer and scheduler state. Best model weights
are separate from last-epoch resume state. Keep the machine awake while it runs.
Check `results/experiment_suite.log` for epoch progress and
`results/suite_status.json` for the current run. The status file records the
last update, so confirm progress in the log or history CSV before assuming a
`running` entry is still active. The eight original-split deep runs are complete;
the two deep geometry-grouped runs were stopped before evaluation.

Run a single model or evaluate saved weights:

```bash
.venv/bin/python src/train_deep.py --model pointnet --points 2048 --epochs 150 --resume
.venv/bin/python src/evaluate_deep.py models/pointnet_2048_rotation.pt
```

Use `--device cpu` or `--device mps` for training when needed. Evaluation defaults
to CPU for portability and accepts `--device`. Fresh-rotation evaluation uses a
fixed seed shared across methods. GPU operations may not be bitwise deterministic.

## Try a prediction in the app

If you downloaded the separate Drive data folders, restore their expected paths
from the extracted project root with `python src/import_split_data.py /path/to/Submission`.
The supplied checkpoint `pointnetpp_2048_no_rotation` reproduces the Streamlit
example shown in the updated article.

After installing the requirements, start the local app with:

```bash
.venv/bin/streamlit run app.py
```

Open the local address Streamlit prints. Choose a built-in labeled particle to
see whether the model was right, or upload an STL, OBJ or PLY mesh, an `(N, 3)`
`.npy` array, or a CSV with `x,y,z` columns. The optional known label lets you
check a single uploaded prediction. The app reports saved accuracy on labeled
test and boundary sets. A confidence score on one upload is not an accuracy
measurement. Only fully trained and evaluated models appear in the selector.

## Outputs

Run `.venv/bin/python src/sensitivity_analysis.py` to compare the completed runs
without retraining. Tables, figures and a readable report are saved in
`results/sensitivity_analysis/`. The analysis covers point count, extra training
rotations, fresh test rotations, rule cutoffs and per-class sensitivity (recall).
Confidence intervals resample exact geometry groups together. The strongest
observed deep boundary run is `pointnetpp_2048_no_rotation` (87.88% accuracy);
the tuned rule reaches 100% on that constructed set. Random Forest reaches 100%
on the original and classical geometry-grouped tests. Deep grouped results are
unavailable, so these results do not establish one overall winner.

Ready-to-use figures with descriptive titles and captions are in
`Figures_for_Report_and_Video/`. `src/build_report.py` refreshes them when new
evaluations finish.

- `data/{full,boundary}/descriptors.csv`: measured factors and geometry hashes.
- `models/*random_forest.joblib`: fitted classical models.
- `models/*.pt`: best deep weights, configuration and selected epoch.
- `results/<run>/history.csv`: loss, validation macro-F1 and epoch timing.
- `results/<run>/last_checkpoint.pt`: training resume state.
- `results/<run>/metrics.json`: metrics, per-class reports and confusion matrices.
- `results/<run>/*predictions.csv`: held-out predictions and disagreements.
- `results/<run>/*.png`: confusion matrices, embedding and comparison plots.
- `results/comparison.csv`: combined completed scientific evaluations.
- `docs/PROJECT_REPORT.md`: report regenerated from actual saved results.

Boundary four-class macro-F1 includes two absent ground-truth classes as zero.
`macro_f1_present_classes` averages the two present classes and is used in the
report. Accuracy and prediction agreement remain the main boundary measures.

## Existing dataset generators

The original generation scripts remain available. Re-running `src/generate_dataset.py` or
`src/generate_boundary_dataset.py` overwrites the corresponding data. Generation
is not part of the experiment runner. Earlier submission copies are in
`.archive_old/` and should not be used as the final submission.

## References

- Qi et al., [PointNet](https://arxiv.org/abs/1612.00593), 2017.
- Qi et al., [PointNet++](https://arxiv.org/abs/1706.02413), 2017.

## Current submission package

The upload guide is `submission/README_FIRST.md`. The current archive is `submission/Code_to_submit/Code_and_Models.zip`. The IEEE-style main report is in `submission/Report/`, and supporting sensitivity results are in `submission/Sensitivity_Analysis/`. `submission/VideoPPT/Particle_Shape_Classification.pptx` contains 16 editable slides with narration in speaker notes. The matching script and live demo guide are alongside it. The presenter must add identity details, final public links and the video recording.
