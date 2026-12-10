# 3D Particle Shape Classification

## Abstract

This study compares five approaches to classify synthetic 3D particles as spherical, angular, elongated or platy. Two methods apply rules to measured shape factors, Random Forest learns from the same factors, and PointNet and PointNet++ learn from surface point clouds. Results on an ordinary test split and a separate boundary set show how evaluation design changes the apparent performance of a model. Density and rotation variants were evaluated, as were classical methods on a geometry-grouped split; deep geometry-grouped results are not available.

## Background and literature

Particle morphology is useful for powder and aggregate quality control. Conventional scalar summaries discard some surface information. This project tests whether networks that consume the sampled surface improve classification compared with transparent scalar rules and Random Forest.

[PointNet (Qi et al., 2017)](https://arxiv.org/abs/1612.00593) uses shared pointwise operations and symmetric pooling to process unordered point sets. Learned transforms encourage alignment. [PointNet++ (Qi et al., 2017)](https://arxiv.org/abs/1706.02413) adds hierarchical neighbourhood aggregation to capture local geometric structure. These papers motivate the two implemented models, but do not establish performance on this particle dataset.

## Dataset and preprocessing

The main dataset has 8,000 particles, balanced across spherical, angular, elongated and platy classes. Original splits contain 5,600 training, 1,200 validation and 1,200 test particles. The separate boundary dataset contains 400 elongated and 400 platy particles. Labels come from generator identity, independently of baseline predictions.

Each 64-cubed binary volume produces a marching-cubes mesh and 2,048 surface points. Clouds are centred, scaled into a unit sphere and randomly rotated. Training applies fresh proper 3D rotations, clipped Gaussian jitter and point selection. Validation and test point selection are deterministic. Raw reference volumes retain original scale for geometric measurements.

## Methods

Sphericity is pi^(1/3) times (6V)^(2/3) divided by A. V and A come from the same unnormalised triangular mesh. PCA standard deviations are ordered major, middle and minor. Dimensionless descriptors are sphericity, major/middle elongation, middle/minor flatness and major/minor aspect ratio. PCA axes are coordinate standard deviations, not calibrated physical diameters.

The fixed classifier assigns elongated for elongation at least 2, otherwise platy for flatness at least 2, otherwise spherical for sphericity at least 0.9, otherwise angular. A separate tuned rule searches equal elongation/flatness cutoffs from 1.3 to 2.5 and sphericity from 0.80 to 0.96, using validation macro-F1 only. Stable grid order breaks ties. Test and boundary labels never select thresholds.

Random Forest uses 300 trees and balanced class weights. Its scaler fits training data only. The four scale-independent descriptors exclude generation parameters and sample identifiers. Scaling is included for a reproducible feature pipeline, although tree splits do not require it.

PointNet includes 3D input and 64D feature transforms, shared MLPs, global max pooling and a four-class head. PointNet++ uses two radius-based set-abstraction stages with 256 and 64 farthest-point centres, radii 0.2 and 0.4, and up to 32 and 64 neighbours, followed by global aggregation. Both are local implementations rather than claims of exact reproduction of the original authors' training configurations.

Deep training uses Adam at 0.001, batch size 32, cross-entropy with 0.1 label smoothing and validation macro-F1 selection. Training allows up to 150 epochs with patience 20 and learning-rate reduction after validation plateaus. Best weights, resumable optimizer state and epoch logs are saved. Boundary particles never enter training or validation.

## Clean-test results

| Test protocol | Method | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Original split | Fixed rule | 95.83% | 0.9584 |
| Original split | Tuned rule | 99.92% | 0.9992 |
| Original split | Random Forest | 100.00% | 1.0000 |
| Geometry-grouped | Fixed rule | 96.28% | 0.9625 |
| Geometry-grouped | Tuned rule | 68.34% | 0.6417 |
| Geometry-grouped | Random Forest | 100.00% | 1.0000 |
| Original split | PointNet 1024 rotation | 99.75% | 0.9975 |
| Original split | PointNet 2048 no rotation | 99.92% | 0.9992 |
| Original split | PointNet (2,048 points) | 99.92% | 0.9992 |
| Original split | PointNet 512 rotation | 100.00% | 1.0000 |
| Original split | PointNet++ 1024 rotation | 100.00% | 1.0000 |
| Original split | PointNet++ 2048 no rotation | 99.92% | 0.9992 |
| Original split | PointNet++ (2,048 points) | 99.92% | 0.9992 |
| Original split | PointNet++ 512 rotation | 99.92% | 0.9992 |

The original and geometry-grouped protocols use different test samples and must be interpreted separately. Compare methods within a protocol. Original splits contain repeated geometries and primarily measure performance on additional surface samples and orientations from a limited shape library.

### Per-class F1 on the original test split

| Method | Spherical F1 | Angular F1 | Elongated F1 | Platy F1 |
|---|---:|---:|---:|---:|
| Fixed rule | 0.976 | 0.919 | 0.942 | 0.997 |
| Tuned rule | 1.000 | 0.998 | 0.998 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |
| PointNet | 1.000 | 0.998 | 1.000 | 0.998 |
| PointNet++ | 1.000 | 0.998 | 1.000 | 0.998 |

The class-level scores and confusion matrices help reveal errors that one overall accuracy number can hide.

## Boundary results

| Test protocol | Method | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Original split | Fixed rule | 0.25% | 0.0050 |
| Original split | Tuned rule | 100.00% | 1.0000 |
| Original split | Random Forest | 80.12% | 0.8773 |
| Geometry-grouped | Fixed rule | 0.25% | 0.0050 |
| Geometry-grouped | Tuned rule | 100.00% | 1.0000 |
| Geometry-grouped | Random Forest | 71.12% | 0.8006 |
| Original split | PointNet 1024 rotation | 74.75% | 0.8310 |
| Original split | PointNet 2048 no rotation | 58.25% | 0.6460 |
| Original split | PointNet (2,048 points) | 52.62% | 0.5529 |
| Original split | PointNet 512 rotation | 72.38% | 0.8092 |
| Original split | PointNet++ 1024 rotation | 83.50% | 0.9012 |
| Original split | PointNet++ 2048 no rotation | 87.88% | 0.9270 |
| Original split | PointNet++ (2,048 points) | 62.62% | 0.7053 |
| Original split | PointNet++ 512 rotation | 84.75% | 0.9097 |

Boundary macro-F1 above averages only the two ground-truth classes present. JSON also includes a four-class macro-F1, where absent classes contribute zero. The primary boundary summaries are accuracy against construction labels, model agreement and inspected disagreements. Boundary results do not represent a balanced four-class test.

The original fixed rule scores 0.25% boundary accuracy, while the original validation-tuned rule scores 100%. This is consistent with a mismatch between generator axis ratios and surface-sampled PCA ratios. The current boundary set is near a generator ratio of 2, but is not a difficult boundary for the validation-selected rule. Any claim that deep learning necessarily improves boundary accuracy by 10 to 20 percentage points is unsupported by these baseline results.

### Deep versus classical predictions on the boundary set

| Deep model | Agreement with fixed rule | Agreement with tuned rule | Agreement with RF | Deep accuracy | Deep-only correct | Tuned-rule-only correct |
|---|---:|---:|---:|---:|---:|---:|
| pointnet_2048_rotation | 47.4% | 52.6% | 71.5% | 52.6% | 0 | 379 |
| pointnetpp_2048_rotation | 36.8% | 62.6% | 80.1% | 62.6% | 0 | 299 |

Agreement measures matching predictions, while accuracy compares each prediction to the known generator label. The disagreement maps below show where the learned and tuned-rule predictions differ.

![PointNet boundary disagreement map](../Figures_for_Report_and_Video/09_PointNet_Boundary_Disagreements.png)

![PointNet++ boundary disagreement map](../Figures_for_Report_and_Video/10_PointNet++_Boundary_Disagreements.png)

## Geometry audit and additional protocol

There are only 2,075 distinct voxel geometries among 8,000 samples. Of 1,200 original test samples, 916 have geometry also present in training. In the boundary data, 205 samples share geometry with original training (38 distinct boundary geometries in total). Different random surface samples and orientations do not remove this overlap.

An additional geometry-grouped split assigns each exact voxel hash to one main split within its class. It retains the original dataset and split files. Because group sizes differ, its sample counts are not exactly 70/15/15 or class balanced. Exact voxel overlap between its main train/validation/test sets is zero, but similar shapes can remain. Boundary overlap is separately reported and has not been removed. A stronger future dataset should reserve entire shape families or parameter intervals.

## Additional experiments

The experiment runner trains both models at 2,048 points, repeats them at 512 and 1,024 points, and trains 2,048-point variants without fresh rotation augmentation. Evaluation also tests a deterministic fresh random rotation. Because the original stored clouds already contain random orientations, the rotation ablation isolates extra training-time augmentation rather than axis alignment versus random orientation.

The visual comparisons include confusion matrices, shape-factor plots, learned-feature embeddings and example boundary particles. Threshold sensitivity was measured on validation data while optimising the sphericity cutoff at each ratio threshold.

### Shape factors and learned features

#### PointNet

| Classical factor space | Learned feature embedding |
|---|---|
| ![Shape-factor scatter](../Figures_for_Report_and_Video/05_Shape_Factor_Space.png) | ![t-SNE feature embedding](../Figures_for_Report_and_Video/11_PointNet_Learned_Embedding.png) |

#### PointNet++

| Classical factor space | Learned feature embedding |
|---|---|
| ![Shape-factor scatter](../Figures_for_Report_and_Video/05_Shape_Factor_Space.png) | ![t-SNE feature embedding](../Figures_for_Report_and_Video/12_PointNet++_Learned_Embedding.png) |


The factor plot uses PCA elongation and flatness; the embedding plot reduces learned high-dimensional features with t-SNE. The axes have different meanings, so compare their class separation rather than numerical positions.

### Point density and rotation ablations

| Model | Points | Extra training rotation | Clean macro-F1 | Fresh-rotation macro-F1 | Boundary accuracy |
|---|---:|---|---:|---:|---:|
| pointnet | 512 | Yes | 1.000 | 0.999 | 72.4% |
| pointnet | 1024 | Yes | 0.997 | 0.997 | 74.8% |
| pointnet | 2048 | Yes | 0.999 | 1.000 | 52.6% |
| pointnet | 2048 | No | 0.999 | 0.999 | 58.2% |
| pointnetpp | 512 | Yes | 0.999 | 1.000 | 84.8% |
| pointnetpp | 1024 | Yes | 1.000 | 1.000 | 83.5% |
| pointnetpp | 2048 | Yes | 0.999 | 0.998 | 62.6% |
| pointnetpp | 2048 | No | 0.999 | 1.000 | 87.9% |

![Validation threshold sensitivity](../Figures_for_Report_and_Video/06_Threshold_Sensitivity.png)

The rule thresholds were selected with validation macro-F1. Test and boundary labels did not influence that choice.

## Sensitivity analysis and demonstration

The reproducible analysis in `src/sensitivity_analysis.py` compares eight completed deep configurations using saved, aligned predictions. Standalone submission reports are in `submission/Sensitivity_Analysis/`. Each configuration has one training seed. Point count, extra training rotation, a fresh evaluation rotation, per-class recall and validation-selected thresholds are examined separately.

PointNet++ with 2,048 points and no extra training rotations reaches 87.875% on boundary examples, compared with 62.625% for its corresponding extra-rotation run. The paired difference is 25.25 percentage points with a geometry-bootstrap 95% interval of 22.52 to 28.30. Relative to Random Forest, the boundary difference is 7.75 points with interval 0.56 to 15.11. These exploratory intervals resample exact geometries within class 2,000 times with seed 20261029. They do not measure variation across training seeds, correct for multiple comparisons, or establish external validity. A 100% bootstrap interval does not prove zero population error.

For this deep checkpoint, an additional evaluation rotation changes boundary accuracy from 87.875% to 87.50%, while 12.625% of labels change. Its elongated/platy recalls are 97.75%/78.00%, compared with Random Forest's 99.00%/61.25%. More points or extra rotations do not consistently improve these single-seed runs.

The real Streamlit demonstration loads `pointnetpp_2048_no_rotation.pt`. The saved example `spherical_01700` predicts spherical with softmax score 88.1%. The score describes that example, rather than test accuracy. The app currently exposes deep checkpoints. Classical rule and forest results come from the saved evaluation files.

Random Forest is the strongest fully evaluated learned baseline across the original and grouped tests, the tuned rule leads on this constructed boundary set, and this PointNet++ run leads among completed deep boundary configurations. Model choice therefore depends on the evaluation task. No completed grouped deep evaluation is available.

## Critical discussion

High Random Forest accuracy demonstrates that the current synthetic classes are strongly separable through a few measured factors. The dataset uses only nine sphere radii, regular ellipsoids for rods and plates, and blocky superellipsoids for angular particles. Normalisation removes radius variation for ideal spheres. Repeated voxel geometry and discrete voxel resolution limit diversity and can exaggerate apparent generalisation.

The geometry-grouped tuned rule can generalise poorly when validation contains only a few sphere geometries. Report this distribution sensitivity instead of retuning on test labels. Voxelisation changes measured sphericity, and PCA ratios on sampled surfaces differ from nominal axis ratios. Claims about real powders, curved rods or irregular fractured particles require further generators or external evaluation.

For the main extra-rotation runs on the current boundary set, PointNet accuracy is 52.6%, PointNet++ accuracy is 62.6%, Random Forest accuracy is 80.1%, and the validation-tuned rule reaches 100.0%. These measured results should guide the conclusion; this synthetic boundary set does not establish a general advantage for any method on real particles. Deep geometry-grouped evaluations are not available, so the deep and classical methods cannot be compared on that split.

## Practical use and ethical limits

Particle shape is useful as one quality-control measurement for powders and aggregates, but this classifier is a research prototype. It was trained only on procedurally generated particles. A high score on this synthetic dataset does not show that it is accurate on microscope images, CT scans, fractured real particles, or powders from a factory. Those uses would require representative real samples, independently checked labels, and testing across scanners, materials and acquisition conditions before decisions rely on its output.

The main dataset contains repeated voxel geometries across the original split, which can make test scores optimistic. The geometry-grouped experiment reduces exact overlap but does not remove similarity between shapes. The boundary set contains only elongated and platy classes, and its chosen parameters favour some methods. These are dataset and evaluation biases, not evidence that any method is universally better. The model may also be sensitive to missing surface points, scan noise, segmentation errors, and objects unlike the training generators. Report confidence as a model score rather than a proven probability of being correct. In a practical system, flag uncertain or unfamiliar cases for human review and audit performance by material and imaging source.

## Frequently asked questions

**Why synthetic particles?** Procedural generators provide known class labels and controlled variations, making the classical and deep methods directly comparable. Synthetic shapes cannot replace external validation on real particles.

**Why does 99% test accuracy not prove deployment readiness?** The original test set shares exact geometries with training, and all samples come from a small family of idealised generators. The grouped split and boundary analysis expose some of this limitation, but real-world testing remains necessary.

**Is the model's confidence the same as accuracy?** No. Accuracy is measured over labeled examples. Confidence is the model's score for one prediction and can be high even when the prediction is wrong.

**Why can a tuned threshold outperform PointNet on the boundary set?** The boundary set is defined using generator ratios, while the classifier uses descriptors measured from voxelised surfaces. A validation-selected ratio cutoff happens to separate these particular boundary samples well. This does not mean that all boundary sets favour thresholds.

**Why use PointNet++ when Random Forest is so accurate?** PointNet++ tests whether local surface structure helps beyond four scalar factors, especially on more diverse or irregular shapes. The present dataset may be too simple to show that advantage.

## Reproduction

The accompanying code, configuration files and saved predictions permit the reported calculations to be repeated. Experiments use seed 42. Exact numerical reproduction across different hardware is not guaranteed.
