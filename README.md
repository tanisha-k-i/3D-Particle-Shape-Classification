# Classifying Synthetic 3D Particle Shapes Using Classical Descriptors and Point Cloud Networks

Classifying 8,000 synthetic 3D particles into **spherical**, **angular**,
**elongated**, and **platy** classes using measured shape descriptors,
Random Forest, PointNet, and PointNet++. The study also includes an 800-particle
boundary set, a geometry-grouped split, point-density and rotation ablations,
and a Streamlit inference demo.

> **Scope:** every particle in this project is procedurally generated. The
> models have **not** been validated on real CT scans, microscope images, or
> industrial powders. High scores on this dataset do not establish real-world
> accuracy. See [Synthetic data versus real CT data](#synthetic-data-versus-real-ct-data).

## Overview

Particle morphology is useful for powder and aggregate quality control.
Conventional scalar descriptors are transparent but discard surface detail.
Point-cloud networks consume the surface directly but are harder to interpret
and need more data. This project compares both families on a controlled
synthetic benchmark with known generator labels.

The main contributions are:

- a 8,000-particle, four-class synthetic dataset with voxel and point-cloud
  representations;
- measured geometric descriptors and two rule-based classifiers;
- Random Forest, PointNet, and PointNet++ baselines;
- an original test split, a geometry-grouped split, and a two-class boundary
  set that stress different kinds of generalisation;
- complete saved metrics, predictions, model weights, and a working inference
  app.

## Problem statement

Given a particle represented either as a `64 × 64 × 64` binary voxel volume or
as 2,048 surface points, predict its shape class:

`spherical`, `angular`, `elongated`, or `platy`.

The experiment asks three questions:

1. How far do four scale-independent geometric descriptors go on this dataset?
2. Do point-cloud networks improve on classical rules and Random Forest?
3. How much do the answers change under a boundary set, a geometry-grouped
   split, point density, and rotation augmentation?

## Dataset

Created by the Python generators in `src/generate_shapes.py`,
`src/generate_dataset.py`, and `src/generate_boundary_dataset.py` with seed 42.
Labels come from the generator family, independently of any classifier
prediction. Full details are in [reports/DATASET_CARD.md](reports/DATASET_CARD.md)
and [data/README.md](data/README.md).

| Property | Value |
|---|---|
| Main particles | 8,000 (2,000 per class) |
| Classes | spherical, angular, elongated, platy |
| Voxel representation | `64 × 64 × 64` binary `uint8` |
| Point-cloud representation | 2,048 surface points, `(2048, 3)` |
| Original training split | 5,600 (1,400 per class) |
| Original validation split | 1,200 (300 per class) |
| Original test split | 1,200 (300 per class) |
| Boundary set | 800 (400 elongated + 400 platy) |
| Distinct exact voxel geometries | 2,075 among the 8,000 main particles |

### Four particle classes

| Class | Generator family | Shape character |
|---|---|---|
| Spherical | Sphere | Round particles across nine radii. |
| Angular | Blocky superellipsoid | Faceted/blocky particles with a controllable exponent. |
| Elongated | Ellipsoid | Rod-like particles with two long axes and one short axis. |
| Platy | Ellipsoid | Disk-like particles flattened along one axis. |

Clouds are centred, scaled into a unit sphere, and randomly rotated before
storage. Descriptor measurements on voxelised/sampled surfaces can differ from
nominal generator axis ratios.

### Geometry audit

The original split is not a clean shape-level split:

- 916 of the 1,200 original test particles share an exact voxel geometry with
  training;
- the boundary set has 205 samples sharing geometry with training;
- a separate geometry-grouped split assigns each exact voxel hash to one main
  split, giving **zero exact overlap** but not necessarily zero shape
  similarity.

The original and grouped protocols use different test samples and must be
interpreted separately. See
[results/geometry_grouped_split.json](results/geometry_grouped_split.json) and
[results/classical/geometry_overlap.json](results/classical/geometry_overlap.json).

### Synthetic data versus real CT data

| | This project | Real CT / industrial particles |
|---|---|---|
| Source | Procedural Python generators | Scanned physical objects |
| Labels | Generator identity | Manual/assay annotation or external ground truth |
| Geometry | Ideal spheres, ellipsoids, blocky superellipsoids | Fractured, porous, irregular, noisy surfaces |
| Diversity | A small shape library (2,075 exact geometries) | Material-, scanner-, and sample-dependent variation |
| What the results show | Behaviour on controlled synthetic shapes | Would require independent validation |

The results in this README are **synthetic-data results only**. No claim is
made that the classifier is validated on real industrial particles.

## Methodology and preprocessing

1. Generate a binary voxel volume for each particle.
2. Extract the surface mesh with marching cubes (`scikit-image`).
3. Sample 2,048 surface points (`src/pointcloud.py`).
4. Centre the cloud and scale it to unit radius.
5. Apply a random proper 3D rotation for the stored cloud.
6. During deep training, apply fresh rotations, clipped Gaussian jitter, and
   random point selection. Validation/test point selection is deterministic.
7. Measure descriptors from the unnormalised mesh and the PCA of the sampled
   surface points (`src/extract_descriptors.py`).

The four scale-independent descriptors are:

| Descriptor | Definition |
|---|---|
| Sphericity | `π^(1/3) · (6V)^(2/3) / A`, with mesh volume `V` and surface area `A` |
| Elongation | PCA major standard deviation / middle standard deviation |
| Flatness | PCA middle / minor |
| PCA aspect ratio | PCA major / minor |

PCA axes are coordinate standard deviations, not calibrated physical
diameters.

## Models and algorithms

### Geometric rules

The **fixed rule** applies a precedence chosen before evaluation:

```text
if elongation >= 2:      elongated
elif flatness >= 2:      platy
elif sphericity >= 0.9:  spherical
else:                    angular
```

The **tuned rule** searches equal elongation/flatness cutoffs from 1.3 to 2.5
and a sphericity cutoff from 0.80 to 0.96, selecting on validation macro-F1
only. The selected cutoffs are elongation `1.45`, flatness `1.45`, and
sphericity `0.91`. Test and boundary labels never select thresholds.

### Random Forest

300 trees with balanced class weights, trained on the four descriptors. A
`StandardScaler` is fitted on training data only. Scaling is included for a
reproducible feature pipeline even though tree splits do not require it.

### PointNet

A local implementation (`src/pointnet_models.py`) with 3D input and 64D feature
transforms, shared MLPs, global max pooling, and a four-class head.

### PointNet++

Two radius-based set-abstraction stages with 256 and 64 farthest-point centres,
radii 0.2 and 0.4, and up to 32 and 64 neighbours, followed by global
aggregation. Both implementations are local rather than exact reproductions of
the original authors' training configurations.

### Training configuration

| Setting | Value |
|---|---|
| Optimiser | Adam, learning rate `1e-3` |
| Batch size | 32 |
| Loss | Cross-entropy with 0.1 label smoothing |
| Model selection | Validation macro-F1 |
| Max epochs | 150 |
| Early-stopping patience | 20 |
| Seed | 42 |
| Device | CUDA, then Apple MPS, then CPU |

## Training and evaluation methodology

- **Original test split:** 1,200 held-out particles from the same generator
  library as training. This split contains repeated exact geometries.
- **Geometry-grouped split:** 5,674 train / 873 validation / 1,453 test
  particles, with exact voxel hashes kept within one split. It is not class
  balanced. Deep grouped runs were stopped before evaluation, so only classical
  results exist for this protocol.
- **Boundary set:** 800 elongated/platy particles near the generator ratio of
  about 2. It measures behaviour on two nearby classes, not balanced four-class
  performance.
- **Fresh-rotation evaluation:** a deterministic extra rotation applied at test
  time to measure orientation sensitivity.
- **Metrics:** accuracy, macro-F1, per-class F1, confusion matrices, prediction
  agreement, and geometry-bootstrap intervals in the sensitivity analysis.
- **Boundary macro-F1:** the primary table averages only the two present
  ground-truth classes. The JSON files also contain a four-class macro-F1 where
  absent classes contribute zero.

## Results

All numbers below come from the saved outputs in `results/`, summarised in
[results/comparison.csv](results/comparison.csv) and
[reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md).

### Clean test results

| Protocol | Method | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Original split | Fixed rule | 95.83% | 0.9584 |
| Original split | Tuned rule | 99.92% | 0.9992 |
| Original split | Random Forest | **100.00%** | **1.0000** |
| Geometry-grouped | Fixed rule | 96.28% | 0.9625 |
| Geometry-grouped | Tuned rule | 68.34% | 0.6417 |
| Geometry-grouped | Random Forest | **100.00%** | **1.0000** |
| Original split | PointNet, 1,024 pts, rotation | 99.75% | 0.9975 |
| Original split | PointNet, 2,048 pts, no rotation | 99.92% | 0.9992 |
| Original split | PointNet, 2,048 pts, rotation | 99.92% | 0.9992 |
| Original split | PointNet, 512 pts, rotation | **100.00%** | **1.0000** |
| Original split | PointNet++, 1,024 pts, rotation | **100.00%** | **1.0000** |
| Original split | PointNet++, 2,048 pts, no rotation | 99.92% | 0.9992 |
| Original split | PointNet++, 2,048 pts, rotation | 99.92% | 0.9992 |
| Original split | PointNet++, 512 pts, rotation | 99.92% | 0.9992 |

The original and grouped rows are separate protocols with different test
samples. Do not compare their accuracies directly.

### Per-class F1 on the original test split

| Method | Spherical | Angular | Elongated | Platy |
|---|---:|---:|---:|---:|
| Fixed rule | 0.976 | 0.919 | 0.942 | 0.997 |
| Tuned rule | 1.000 | 0.998 | 0.998 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |
| PointNet (2,048) | 1.000 | 0.998 | 1.000 | 0.998 |
| PointNet++ (2,048) | 1.000 | 0.998 | 1.000 | 0.998 |

### Boundary-test results

The boundary set contains only elongated and platy ground truth. Macro-F1 is
averaged over the two present classes.

| Protocol | Method | Accuracy | Macro-F1 (present) |
|---|---|---:|---:|
| Original split | Fixed rule | 0.25% | 0.0050 |
| Original split | Tuned rule | **100.00%** | **1.0000** |
| Original split | Random Forest | 80.12% | 0.8773 |
| Geometry-grouped | Fixed rule | 0.25% | 0.0050 |
| Geometry-grouped | Tuned rule | **100.00%** | **1.0000** |
| Geometry-grouped | Random Forest | 71.12% | 0.8006 |
| Original split | PointNet, 1,024 pts, rotation | 74.75% | 0.8310 |
| Original split | PointNet, 2,048 pts, no rotation | 58.25% | 0.6460 |
| Original split | PointNet, 2,048 pts, rotation | 52.62% | 0.5529 |
| Original split | PointNet, 512 pts, rotation | 72.38% | 0.8092 |
| Original split | PointNet++, 1,024 pts, rotation | 83.50% | 0.9012 |
| Original split | PointNet++, 2,048 pts, no rotation | **87.88%** | **0.9270** |
| Original split | PointNet++, 2,048 pts, rotation | 62.62% | 0.7053 |
| Original split | PointNet++, 512 pts, rotation | 84.75% | 0.9097 |

The fixed rule collapses on this set (0.25%), while the validation-tuned rule
reaches 100%. That is a consequence of how the boundary set was constructed:
its generator ratios sit near the tuned ratio cutoff, and the rule uses PCA
ratios measured from sampled surfaces. It is not evidence that a rule will
always beat a network. Among completed deep runs, PointNet++ with 2,048 points
and no extra training rotations is strongest at 87.88%.

### Point density and rotation ablations

| Model | Points | Extra training rotation | Clean macro-F1 | Fresh-rotation macro-F1 | Boundary accuracy |
|---|---:|---|---:|---:|---:|
| PointNet | 512 | Yes | 1.000 | 0.999 | 72.4% |
| PointNet | 1,024 | Yes | 0.997 | 0.997 | 74.8% |
| PointNet | 2,048 | Yes | 0.999 | 1.000 | 52.6% |
| PointNet | 2,048 | No | 0.999 | 0.999 | 58.2% |
| PointNet++ | 512 | Yes | 0.999 | 1.000 | 84.8% |
| PointNet++ | 1,024 | Yes | 1.000 | 1.000 | 83.5% |
| PointNet++ | 2,048 | Yes | 0.999 | 0.998 | 62.6% |
| PointNet++ | 2,048 | No | 0.999 | 1.000 | **87.9%** |

More points or extra rotations do **not** consistently improve the boundary results.
Each deep configuration has one training seed, so these are observed ablation
differences rather than repeated-run causal estimates.

### What the results mean

- The four descriptors already separate these synthetic classes almost
  perfectly: Random Forest reaches 100% on both the original and grouped tests.
- The original test score is optimistic because 916 test particles repeat
  training geometry. The grouped tuned-rule result (68.34%) shows how sensitive
  a threshold rule can be to the validation class distribution.
- On the constructed boundary set, the tuned rule leads (100%), Random Forest
  is next among classical methods (80.12%), and the best completed deep run is
  PointNet++ at 87.88%.
- There is **no single overall winner**: the ranking depends on the evaluation
  cohort. No deep geometry-grouped evaluation is available.
- High accuracy here reflects a strongly separable synthetic benchmark, not
  deployment readiness.

## Inference application

The Streamlit demo is in `app/streamlit_app.py`:

```bash
streamlit run app/streamlit_app.py
```

Choose a built-in labeled particle or upload an STL, OBJ, PLY, `(N, 3)` `.npy`
array, or CSV with `x, y, z` columns. The app shows the predicted class, softmax
score, 3D view, and saved test/boundary metrics for the selected checkpoint.
Only fully trained and evaluated deep checkpoints appear in the selector.

A screenshot is available at
[results/sensitivity_analysis/streamlit_demo.jpg](results/sensitivity_analysis/streamlit_demo.jpg).
The app's confidence score is not a calibrated probability of correctness.

## Installation

The workspace used Python 3.12.

```bash
git clone https://github.com/tanisha-k-i/3D-Particle-Shape-Classification.git
cd 3D-Particle-Shape-Classification

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists the direct imports plus SciPy as a transitive
scientific dependency. `requirements_versions.txt` records the exact workspace
versions:

```bash
pip install -r requirements_versions.txt   # optional; recorded environment
```

The pinned versions may not resolve on every platform or Python build.

## Data and model availability

Tracked in this GitHub repository:

- metadata, descriptors, and split CSVs (`data/`);
- five model checkpoints (`models/`, about 26 MB);
- evaluation metrics, predictions, and sensitivity analysis (`results/`).

Not tracked because of size:

- the raw point clouds and voxel volumes (about 1.2 GB in this workspace, and
  larger when complete).

The raw arrays are distributed through Google Drive:
[project dataset folder](https://drive.google.com/drive/folders/1HonyWuZXP89e_hFgJkT0Zg4ykk0cmgJB?usp=drive_link).

```bash
pip install gdown
export DRIVE_FOLDER_URL="https://drive.google.com/drive/folders/1HonyWuZXP89e_hFgJkT0Zg4ykk0cmgJB"
gdown --folder "$DRIVE_FOLDER_URL" -O data/raw
python src/import_split_data.py data/raw
```

The local raw copy is incomplete (8,799 of the expected 17,600 `.npy` files),
so the import command will stop on its count checks until the full download is
restored. See [data/README.md](data/README.md) for the expected layout.

## Project structure

```text
.
├── README.md
├── requirements.txt
├── requirements_versions.txt
├── .gitignore
├── app/
│   ├── README.md
│   └── streamlit_app.py           # original app.py, root path adjusted
├── archive/
│   ├── ORIGINAL_README.md        # preserved original README
│   └── Code_and_Models.zip       # legacy submission archive (git-ignored)
├── data/
│   ├── README.md
│   ├── boundary/                # metadata.csv, descriptors.csv
│   ├── full/                    # metadata.csv, descriptors.csv
│   ├── raw/                     # raw arrays, git-ignored
│   └── splits/                  # original + geometry-grouped splits
├── models/
│   ├── classical_grouped_random_forest.joblib
│   ├── classical_random_forest.joblib
│   ├── pointnet_2048_rotation.pt
│   ├── pointnetpp_2048_no_rotation.pt
│   └── pointnetpp_2048_rotation.pt
├── notebooks/
│   └── README.md                # no notebooks existed in the original project
├── reports/
│   ├── PROJECT_REPORT.md
│   ├── DATASET_CARD.md
│   ├── DATASET_CARD_project57.md
│   ├── 3D Particle Shape classification.pdf
│   ├── 3D Particle Shape Classification Report.pdf
│   └── Preprint Article.docx
├── results/
│   ├── comparison.csv
│   ├── classical/
│   ├── classical_grouped/
│   ├── pointnet_*/
│   ├── pointnetpp_*/
│   └── sensitivity_analysis/
└── src/
    ├── app_inference.py
    ├── build_report.py
    ├── check_shape_ratios.py
    ├── classical_experiments.py
    ├── evaluate_deep.py
    ├── experiment_common.py
    ├── extract_descriptors.py
    ├── generate_boundary_dataset.py
    ├── generate_dataset.py
    ├── generate_shapes.py
    ├── geometry_split.py
    ├── import_split_data.py
    ├── pointcloud.py
    ├── pointnet_models.py
    ├── run_experiments.py
    ├── sensitivity_analysis.py
    ├── train_deep.py
    ├── validate_dataset.py
    ├── verify_pipeline.py
    └── visualize_samples.py
```

## Reproducing the experiments

After restoring the full data:

```bash
# Integrity and invariance checks
python src/verify_pipeline.py

# Assemble the split folders (full download required)
python src/import_split_data.py data/raw

# Classical pipeline
python src/extract_descriptors.py
python src/classical_experiments.py
python src/geometry_split.py
python src/classical_experiments.py \
  --metadata data/splits/geometry_grouped.csv --output classical_grouped
python src/build_report.py

# Full deep suite (can take many hours; resumes completed runs)
python -u src/run_experiments.py

# Analysis of saved predictions, without retraining
python src/sensitivity_analysis.py
```

Single-model commands:

```bash
python src/train_deep.py --model pointnet --points 2048 --epochs 150 --resume
python src/evaluate_deep.py models/pointnet_2048_rotation.pt
```

Use `--device cpu` or `--device mps` when needed. Evaluation defaults to CPU.
Fresh-rotation evaluation uses a fixed seed across methods. GPU/MPS operations
may not be bitwise deterministic.

Some original scripts reference `data/pilot/`, which is not included. Those
scripts are kept unchanged for provenance and will need that folder to run.

## Limitations and future improvements

**Limitations**

- Synthetic generators are idealised: spheres, ellipsoids, and blocky
  superellipsoids. They do not represent fractured, porous, or irregular real
  particles.
- Only 2,075 exact voxel geometries exist among 8,000 samples, and the original
  split repeats geometry across train/test.
- The geometry-grouped split removes exact overlap but not shape similarity.
- The boundary set contains only two classes and was constructed with generator
  ratios that favour some methods.
- Deep configurations have a single training seed; no seed-variance estimate
  exists.
- Deep grouped evaluations are unavailable, so classical and deep methods
  cannot be compared on that protocol.
- Voxel resolution (64³) changes measured sphericity and PCA ratios.
- Softmax confidence is not calibrated and should not be read as accuracy.
- The Streamlit app is a demonstration, not a validated measurement instrument.

**Future improvements**

- Validate on real CT or microscope data with independently checked labels,
  across scanners, materials, and acquisition conditions.
- Add more diverse generators: fractured particles, curved rods, irregular
  flakes, surface noise, and missing points.
- Reserve entire shape families or parameter intervals for test, rather than
  grouping only exact voxel hashes.
- Repeat deep runs across multiple seeds and report uncertainty across seeds.
- Finish deep geometry-grouped evaluations.
- Calibrate confidence and add out-of-distribution/uncertainty flags.
- Add automated tests and continuous integration around `verify_pipeline.py`.

## References

- Qi et al., [PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation](https://arxiv.org/abs/1612.00593), 2017.
- Qi et al., [PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space](https://arxiv.org/abs/1706.02413), 2017.

## Reports and provenance

- [PROJECT_REPORT.md](reports/PROJECT_REPORT.md)
- [DATASET_CARD.md](reports/DATASET_CARD.md)
- [3D Particle Shape classification.pdf](reports/3D%20Particle%20Shape%20classification.pdf)
- [3D Particle Shape Classification Report.pdf](reports/3D%20Particle%20Shape%20Classification%20Report.pdf)
- [Preprint Article.docx](reports/Preprint%20Article.docx)
- [Sensitivity analysis summary](results/sensitivity_analysis/README.md)
- [Original README](archive/ORIGINAL_README.md)

The original project README is preserved in `archive/` rather than overwritten.
