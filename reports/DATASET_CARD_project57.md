# Dataset Card — Project 57: 3D Particle Shape Classification

## 1. Project

**Project title:** 3D Particle Shape Classification

The aim of this project is to classify synthetic 3D particles into four shape classes:

- Spherical
- Angular / Blocky
- Elongated / Rod-like
- Platy / Disk-like

The dataset is procedurally generated because the project requires exact shape-class labels and controlled geometric variation.

---

## 2. Dataset Source

The dataset is **synthetic and generated locally using Python**.

No external CT dataset or manual annotation is used.

Each particle is generated using a known geometric rule, so the class label is known automatically at generation time.

Main Python libraries used:

- NumPy
- SciPy
- scikit-image
- trimesh
- pandas
- matplotlib
- scikit-learn

---

## 3. Main Dataset Size

The main dataset contains:

| Class | Number of Samples |
|---|---:|
| Spherical | 2000 |
| Angular / Blocky | 2000 |
| Elongated | 2000 |
| Platy | 2000 |
| **Total** | **8000** |

The main dataset is divided using a stratified 70/15/15 split:

| Split | Samples |
|---|---:|
| Training | 5600 |
| Validation | 1200 |
| Testing | 1200 |
| **Total** | **8000** |

Each class contributes:

- 1400 training samples
- 300 validation samples
- 300 testing samples

Random seed used for main dataset generation:

`42`

---

## 4. Data Representation

Each generated particle is stored in two forms.

### Point Cloud

Each particle surface is represented by:

`2048 × 3`

floating-point values.

Each row contains:

`x, y, z`

coordinates of one surface point.

Point clouds are stored as:

`.npy`

Before saving, each point cloud is:

1. centred around its centroid,
2. scaled to fit inside a unit sphere,
3. randomly rotated in 3D.

The point clouds are the primary input representation intended for PointNet and PointNet++.

### Binary Voxel Volume

Each particle also has a reference binary volume of shape:

`64 × 64 × 64`

where:

- `1` represents particle voxels
- `0` represents background voxels

Volumes are stored as `.npy` arrays using `uint8`.

The 64³ voxel resolution is an implementation choice used for this dataset.

---

## 5. Shape Generation

### Spherical

Spherical particles are generated using spheres with randomly selected radii.

Current radius range:

`12–20 voxels`

### Angular / Blocky

Angular particles are generated as blocky superellipsoids.

Random parameters include:

- x radius: 12–19 voxels
- y radius: 12–19 voxels
- z radius: 12–19 voxels
- superellipsoid exponent: approximately 3.5–7.0

Higher exponents produce flatter surfaces and sharper/blockier boundaries than an ordinary ellipsoid.

### Elongated

Elongated particles are generated using ellipsoids with one major axis longer than the two minor axes.

Target aspect-ratio range:

approximately `2:1–5:1`

### Platy

Platy particles are flattened ellipsoids with two large dimensions and one much smaller dimension.

Target flatness-ratio range:

approximately `2.5:1–5:1`

---

## 6. Surface Point Extraction

The binary voxel volume is first converted to a triangular surface mesh using:

`skimage.measure.marching_cubes`

Surface points are then sampled from the triangular mesh using:

`trimesh.sample.sample_surface`

Exactly 2048 surface points are sampled for every particle.

---

## 7. Ground-Truth Labels

Class labels do not require manual annotation.

The label comes directly from the procedural generator used to create the particle.

For example:

- sphere generator → `spherical`
- blocky superellipsoid generator → `angular`
- elongated ellipsoid generator → `elongated`
- flattened ellipsoid generator → `platy`

Therefore the class label is known by construction.

---

## 8. Dataset Files

Main dataset:

`data/full/`

contains:

- `pointclouds/`
- `volumes/`
- `metadata.csv`

Split information:

`data/splits/`

contains:

- `full_train.csv`
- `full_validation.csv`
- `full_test.csv`

The metadata CSV records information including:

- sample ID
- class
- dataset split
- point-cloud path
- volume path
- number of surface points
- generation parameters where applicable

---

## 9. Dataset Validation

An automated validation script was run after generation.

The following checks passed:

- Total samples = 8000
- Spherical samples = 2000
- Angular samples = 2000
- Elongated samples = 2000
- Platy samples = 2000
- Training samples = 5600
- Validation samples = 1200
- Testing samples = 1200
- Duplicate sample IDs = 0
- Every point cloud has shape `(2048, 3)`
- Every volume has shape `(64, 64, 64)`
- No invalid NaN or infinite point coordinates were found

Result:

**Dataset validation passed.**

---

## 10. Boundary-Case Dataset

The project specification additionally calls for a separate boundary-case dataset that is not used for training.

If generated, it is stored separately under:

`data/boundary/`

The current boundary-set design focuses on elongated and platy particles near an experimental aspect/flatness ratio of approximately 2:1.

This numerical threshold is an implementation choice for the experiment, not a fixed threshold supplied by the project specification.

Boundary samples must remain separate from training and validation data.

---

## 11. Reproducibility

Important generation scripts:

- `src/generate_shapes.py`
- `src/pointcloud.py`
- `src/generate_dataset.py`
- `src/validate_dataset.py`
- `src/visualize_samples.py`
- `src/check_shape_ratios.py`

The main dataset can be regenerated using:

```bash
python3 src/generate_dataset.py