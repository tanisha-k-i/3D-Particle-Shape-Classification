# Dataset card: synthetic 3D particle shapes

## Source and purpose

Python generators create spherical, angular/blocky, elongated, and platy particles. Labels come from the generator family. No CT scans, microscope images, personal data, or manually annotated real particles enter this dataset. Controlled shape parameters allow comparisons between measured descriptors and point cloud networks.

## Samples and representations

The main dataset contains 8,000 particles, 2,000 per class, generated with seed 42. Each particle has a binary uint8 volume of 64 x 64 x 64 voxels and a surface cloud of 2,048 three-dimensional points. Clouds are centered, scaled to unit radius, and randomly rotated before storage. Additional training rotations are a separate experimental setting. Descriptor measurements on voxelized/sampled surfaces can differ from nominal generator axis ratios.

| Original split | Total | Per class | Download folder |
|---|---:|---:|---|
| Training | 5,600 | 1,400 | Training_Data |
| Validation | 1,200 | 300 | Validation_Data |
| Testing | 1,200 | 300 | Testing_Data |

The separate boundary set contains 800 examples: 400 elongated and 400 platy. It probes nearby shape categories, rather than four-class population performance. Its folder is Boundary_Data. Every download folder contains pointclouds/ and volumes/ arrays. Metadata and split identifiers accompany the code.

## Geometry audit

There are 2,075 distinct exact voxel geometries in the main 8,000 samples. In the original test, 916 of 1,200 samples share geometry with training. The test contains 414 distinct geometries. The boundary set contains 38 distinct geometries, and 205 of its samples share geometry with original training. The number 205 counts samples, not distinct geometries.

The additional geometry-grouped main split contains 5,674 training, 873 validation, and 1,453 test samples. Each exact voxel hash belongs to only one main split. Grouped test counts are spherical 460, elongated 428, angular 301, and platy 264. This split is not class balanced. Similar shapes remain possible. There are 146 boundary samples sharing geometry with grouped training. Boundary overlap has not been removed.

## Reproduction

From the extracted code root:

```bash
python src/import_split_data.py /path/to/Submission
python src/verify_pipeline.py
python src/sensitivity_analysis.py
```

For generation settings, see src/generate_dataset.py, src/generate_shapes.py and src/generate_boundary_dataset.py. See src/geometry_split.py for exact voxel grouping. requirements.txt lists dependencies and requirements_versions.txt records the workspace versions.

## Limits and use

Synthetic classes, repeated geometries and regular generators restrict diversity. High accuracy cannot establish reliability on scanned or fractured real particles. Boundary results depend on its chosen generator parameters and two-class composition. One training seed per deep configuration limits conclusions about augmentation and point count. Further tests should use independent real particles, multiple seeds, noise and missing surfaces, and representation across materials and acquisition conditions. Use human review for uncertain or unfamiliar inputs. Softmax confidence is not a calibrated probability of correctness.

## Access

The student supplies the final Drive/dataset URL and checks sharing permissions. A public dataset release or preprint publication has not been verified by this local package.
