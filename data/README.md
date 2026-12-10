# Data

This folder contains the tabular dataset artifacts tracked in Git. The large
point-cloud and voxel arrays are downloaded separately.

All particles are **synthetic**, produced by the Python generators in `src/`.
No CT scans, microscope images, or real industrial particles are part of this
dataset. See `reports/DATASET_CARD.md` for the full dataset card.

## Tracked contents

| Path | Description |
|---|---|
| `full/metadata.csv` | 8,000 main particles: class, original split, generator parameters, and relative paths to each point cloud and voxel volume. |
| `full/descriptors.csv` | Measured sphericity, elongation, flatness, PCA aspect ratio, volumes, surface area, and exact-geometry hash for each main particle. |
| `boundary/metadata.csv` | 800 boundary particles (400 elongated, 400 platy) with target/actual generator ratios. |
| `boundary/descriptors.csv` | The same measured descriptors for the boundary particles. |
| `splits/full_train.csv` | Original 5,600-particle training split. |
| `splits/full_validation.csv` | Original 1,200-particle validation split. |
| `splits/full_test.csv` | Original 1,200-particle test split. |
| `splits/geometry_grouped.csv` | Additional split that keeps each exact voxel hash in only one main split. |

The original split has exact voxel-geometry overlap: 916 of 1,200 test samples
share geometry with training. The geometry-grouped split has zero exact overlap
between its main splits, but similar shapes can remain. See
`results/classical/geometry_overlap.json` and `results/geometry_grouped_split.json`.

## Raw arrays

Each particle has two `.npy` files:

- `pointclouds/<sample_id>.npy` — `(2048, 3)` float surface points.
- `volumes/<sample_id>.npy` — `(64, 64, 64)` binary voxel volume.

Expected raw layout:

```text
data/raw/
├── Training_Data/      # 5,600 point clouds + 5,600 volumes
│   ├── pointclouds/
│   └── volumes/
├── Validation_Data/    # 1,200 + 1,200
├── Testing_Data/       # 1,200 + 1,200
└── Boundary_Data/      #   800 +   800
```

That is 17,600 `.npy` files in total.

> **The raw copy in this workspace is incomplete.** It contains 8,799 `.npy`
> files (Training 5,607, Validation 1,198, Testing 1,202, Boundary 792), so
> `src/import_split_data.py` will stop on its file-count checks until the full
> download is restored.

## Downloading the full dataset from Google Drive

The raw dataset is too large for GitHub and is distributed through Google Drive:
[project dataset folder](https://drive.google.com/drive/folders/1HonyWuZXP89e_hFgJkT0Zg4ykk0cmgJB?usp=drive_link).

```bash
# 1. Download the four folders from Google Drive.
#    The shared folder contains Training_Data, Validation_Data,
#    Testing_Data and Boundary_Data.
pip install gdown
export DRIVE_FOLDER_URL="https://drive.google.com/drive/folders/1HonyWuZXP89e_hFgJkT0Zg4ykk0cmgJB"
gdown --folder "$DRIVE_FOLDER_URL" -O data/raw

# 2. Assemble the layout expected by the scripts.
python src/import_split_data.py data/raw
```

`src/import_split_data.py` copies the arrays to `data/full/` and
`data/boundary/`; those assembled folders are git-ignored. Model checkpoints are
small enough to be tracked and are already in `models/`.
