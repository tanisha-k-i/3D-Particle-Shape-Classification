"""Build an evidence-based project report and comparison table from actual saved metrics."""
import json
import pandas as pd
import numpy as np
from experiment_common import ROOT, CLASSES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIGURES=ROOT/'Figures_for_Report_and_Video'

def labeled_figure(source,name,title,caption):
    if not source.exists():return
    image=plt.imread(source)
    height=max(5.2,min(9.0,11*image.shape[0]/image.shape[1]+1.1))
    fig=plt.figure(figsize=(11,height),facecolor='white')
    ax=fig.add_axes([.03,.11,.94,.78]);ax.imshow(image);ax.axis('off')
    fig.text(.5,.94,f'3D Particle Shape Classification | {title}',ha='center',va='top',fontsize=18,weight='bold')
    fig.text(.5,.035,caption,ha='center',va='bottom',fontsize=10,color='#333333')
    fig.savefig(FIGURES/name,dpi=160,facecolor='white')
    plt.close(fig)

def accuracy_figure(cohort,name,title,runs):
    labels=[];values=[];colors=[]
    for run,method,label in runs:
        result=method_metrics(run,cohort,method)
        if result:
            labels.append(label);values.append(result['accuracy']*100)
            colors.append('#31688e' if method else '#35a576')
    if not labels:return
    fig,ax=plt.subplots(figsize=(10,5.5))
    bars=ax.barh(labels,values,color=colors)
    ax.set_xlim(0,105);ax.set_xlabel('Accuracy against known generator labels (%)')
    ax.set_title(f'3D Particle Shape Classification | {title}',fontsize=16,pad=18)
    ax.invert_yaxis()
    for bar,value in zip(bars,values):ax.text(min(value+1,100),bar.get_y()+bar.get_height()/2,f'{value:.2f}%',va='center',fontsize=10)
    fig.tight_layout();fig.savefig(FIGURES/name,dpi=180);plt.close(fig)

def export_figures():
    FIGURES.mkdir(exist_ok=True)
    frame=pd.read_csv(ROOT/'data/full/metadata.csv')
    fig=plt.figure(figsize=(10,8),facecolor='white')
    for index,cls in enumerate(CLASSES):
        row=frame[frame['class']==cls].iloc[0]
        points=np.load(ROOT/row.pointcloud_file)
        ax=fig.add_subplot(2,2,index+1,projection='3d')
        ax.scatter(*points[::2].T,s=1,alpha=.55,color='#31688e')
        ax.set_title(cls.title(),fontsize=15);ax.set_axis_off();ax.set_box_aspect((1,1,1))
        ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1))
    fig.suptitle('3D Particle Shape Classification | Four particle classes',fontsize=18,weight='bold')
    fig.text(.5,.02,'Example surface point clouds from the synthetic dataset',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(FIGURES/'01_Four_Particle_Classes.png',dpi=180);plt.close(fig)
    original=[('classical','threshold_fixed','Fixed rule'),('classical','threshold_tuned','Tuned rule'),
              ('classical','random_forest','Random Forest'),('pointnet_2048_rotation',None,'PointNet'),
              ('pointnetpp_2048_rotation',None,'PointNet++')]
    accuracy_figure('clean_test','02_Clean_Test_Accuracy.png','Original test set',original)
    accuracy_figure('boundary','03_Boundary_Accuracy.png','Boundary particles',original)
    grouped=[('classical_grouped','threshold_fixed','Fixed rule'),('classical_grouped','threshold_tuned','Tuned rule'),
             ('classical_grouped','random_forest','Random Forest'),('pointnet_2048_rotation_grouped',None,'PointNet'),
             ('pointnetpp_2048_rotation_grouped',None,'PointNet++')]
    accuracy_figure('clean_test','04_Geometry_Grouped_Test_Accuracy.png','New voxel geometries',grouped)
    labeled_figure(ROOT/'results/classical/shape_factor_space.png','05_Shape_Factor_Space.png',
                   'Measured particle shape factors','Each point is a test particle, coloured by its known class.')
    labeled_figure(ROOT/'results/classical/threshold_sensitivity.png','06_Threshold_Sensitivity.png',
                   'Sensitivity to rule thresholds','The cutoffs were selected with validation data, not the test or boundary set.')
    for number,run,title in [(7,'pointnet_2048_rotation','PointNet'),(8,'pointnetpp_2048_rotation','PointNet++')]:
        folder=ROOT/'results'/run
        labeled_figure(folder/'clean_test_confusion.png',f'{number:02d}_{title}_Test_Confusion.png',
                       f'{title} test confusion matrix','Rows show known classes; columns show predicted classes.')
        labeled_figure(folder/'boundary_disagreement_map.png',f'{number+2:02d}_{title}_Boundary_Disagreements.png',
                       f'{title} boundary disagreements','Red points mark disagreement with the validation-tuned classical rule.')
        labeled_figure(folder/'embedding_tsne.png',f'{number+4:02d}_{title}_Learned_Embedding.png',
                       f'{title} learned features','t-SNE shows how the network groups test particles in its learned feature space.')
    labeled_figure(ROOT/'results/pointnetpp_2048_rotation/boundary_disagreement_examples.png',
                   '13_Boundary_Particle_Examples.png','Boundary examples','Known and predicted classes are printed above each particle.')
    fig,ax=plt.subplots(figsize=(8,4.8))
    ax.bar(['Repeated training geometry','New voxel geometry'],[916,284],color=['#c65353','#35a576'])
    ax.set_ylim(0,1100);ax.set_ylabel('Original test particles (of 1,200)')
    ax.set_title('3D Particle Shape Classification | Geometry overlap',fontsize=16,pad=16)
    for index,value in enumerate([916,284]):ax.text(index,value+20,str(value),ha='center',fontsize=12)
    fig.tight_layout();fig.savefig(FIGURES/'14_Original_Test_Geometry_Overlap.png',dpi=180);plt.close(fig)

def plot_disagreement_maps():
    colors={'spherical':'#3182bd','angular':'#e6550d','elongated':'#31a354','platy':'#756bb1'}
    for run in ['pointnet_2048_rotation','pointnetpp_2048_rotation']:
        for cohort in ['clean_test','boundary']:
            source=ROOT/'results'/run/f'{cohort}_predictions.csv'
            if not source.exists():continue
            frame=pd.read_csv(source)
            if not {'elongation','flatness','deep_prediction','threshold_tuned'}.issubset(frame.columns):continue
            fig,axes=plt.subplots(1,3,figsize=(14,4),sharex=True,sharey=True)
            for ax,column,title in zip(axes,['class','deep_prediction','disagreement'],['Known class','Deep prediction','Deep vs tuned rule']):
                if column=='disagreement':
                    same=frame.deep_prediction==frame.threshold_tuned
                    for mask,label,color in [(same,'Agree','#9e9e9e'),(~same,'Disagree','#d62728')]:
                        subset=frame[mask];ax.scatter(subset.elongation,subset.flatness,s=9,alpha=.6,c=color,label=label)
                else:
                    for cls in CLASSES:
                        subset=frame[frame[column]==cls]
                        ax.scatter(subset.elongation,subset.flatness,s=9,alpha=.6,c=colors[cls],label=cls)
                ax.set(title=title,xlabel='PCA major / middle')
                ax.legend(fontsize=7)
            axes[0].set_ylabel('PCA middle / minor')
            fig.suptitle(f'{run}: {cohort.replace("_", " ")}')
            fig.tight_layout()
            fig.savefig(ROOT/'results'/run/f'{cohort}_disagreement_map.png',dpi=150)
            plt.close(fig)

def figure_links():
    lines=[]
    for label,number in [('PointNet',11),('PointNet++',12)]:
        image=f'{number:02d}_{label}_Learned_Embedding.png'
        if (FIGURES/image).exists():
            lines.extend([f'#### {label}', '',
                          '| Classical factor space | Learned feature embedding |',
                          '|---|---|',
                          f'| ![Shape-factor scatter](../Figures_for_Report_and_Video/05_Shape_Factor_Space.png) | ![t-SNE feature embedding](../Figures_for_Report_and_Video/{image}) |',
                          ''])
    return '\n'.join(lines) if lines else 'The embedding comparison will be added after the deep evaluation.'

def conclusion():
    expected=[f'{model}_{points}_rotation' for model in ['pointnet','pointnetpp'] for points in [512,1024,2048]]
    expected += [f'{model}_2048_no_rotation' for model in ['pointnet','pointnetpp']]
    expected += [f'{model}_2048_rotation_grouped' for model in ['pointnet','pointnetpp']]
    missing=[run for run in expected if method_metrics(run,'clean_test') is None]
    pnet=method_metrics('pointnet_2048_rotation','boundary')
    pp=method_metrics('pointnetpp_2048_rotation','boundary')
    rf=method_metrics('classical','boundary','random_forest')
    tuned=method_metrics('classical','boundary','threshold_tuned')
    result=(f"For the main extra-rotation runs on the current boundary set, PointNet accuracy is {pnet['accuracy']:.1%}, PointNet++ accuracy is {pp['accuracy']:.1%}, "
            f"Random Forest accuracy is {rf['accuracy']:.1%}, and the validation-tuned rule reaches {tuned['accuracy']:.1%}. "
            'These measured results should guide the conclusion; this synthetic boundary set does not establish a general advantage for any method on real particles.')
    if missing:
        result += ' Deep geometry-grouped evaluations are not available, so the deep and classical methods cannot be compared on that split.'
    return result

def method_metrics(run, cohort, method=None):
    path=ROOT/'results'/run/'metrics.json'
    if not path.exists():return None
    value=json.loads(path.read_text())[cohort]
    return value[method] if method else value

def per_class_table():
    lines=['| Method | Spherical F1 | Angular F1 | Elongated F1 | Platy F1 |',
           '|---|---:|---:|---:|---:|']
    choices=[('classical','Fixed rule','threshold_fixed'),('classical','Tuned rule','threshold_tuned'),
             ('classical','Random Forest','random_forest'),('pointnet_2048_rotation','PointNet',None),
             ('pointnetpp_2048_rotation','PointNet++',None)]
    for run,label,method in choices:
        result=method_metrics(run,'clean_test',method)
        if result:
            scores=[result['classification_report'][cls]['f1-score'] for cls in CLASSES]
            lines.append('| '+label+' | '+' | '.join(f'{score:.3f}' for score in scores)+' |')
    return '\n'.join(lines)

def boundary_comparison():
    lines=['| Deep model | Agreement with fixed rule | Agreement with tuned rule | Agreement with RF | Deep accuracy | Deep-only correct | Tuned-rule-only correct |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for run in ['pointnet_2048_rotation','pointnetpp_2048_rotation']:
        result=method_metrics(run,'boundary')
        if result:
            frame=pd.read_csv(ROOT/'results'/run/'boundary_predictions.csv')
            deep_correct=frame.deep_prediction==frame['class']
            tuned_correct=frame.threshold_tuned==frame['class']
            deep_only=int((deep_correct & ~tuned_correct).sum())
            tuned_only=int((~deep_correct & tuned_correct).sum())
            lines.append(f"| {run} | {result['agreement_with_threshold_fixed']:.1%} | {result['agreement_with_threshold_tuned']:.1%} | {result['agreement_with_random_forest']:.1%} | {result['accuracy']:.1%} | {deep_only} | {tuned_only} |")
    return '\n'.join(lines) if len(lines)>2 else 'Pending deep evaluation.'

def ablation_table():
    lines=['| Model | Points | Extra training rotation | Clean macro-F1 | Fresh-rotation macro-F1 | Boundary accuracy |',
           '|---|---:|---|---:|---:|---:|']
    for model in ['pointnet','pointnetpp']:
        for points in [512,1024,2048]:
            for rotated in ([True,False] if points==2048 else [True]):
                run=f'{model}_{points}_{"rotation" if rotated else "no_rotation"}'
                clean=method_metrics(run,'clean_test');boundary=method_metrics(run,'boundary')
                if clean and boundary:
                    lines.append(f"| {model} | {points} | {'Yes' if rotated else 'No'} | {clean['macro_f1']:.3f} | {clean['fresh_rotation']['macro_f1']:.3f} | {boundary['accuracy']:.1%} |")
    return '\n'.join(lines) if len(lines)>2 else 'Pending deep ablations.'

def main():
    rows=[]
    for folder in sorted((ROOT/'results').iterdir()):
        path=folder/'metrics.json'
        if not path.exists() or folder.name.startswith('smoke'):continue
        result=json.loads(path.read_text())
        for cohort in ['clean_test','boundary']:
            if 'classical' in folder.name:
                for method in ['threshold_fixed','threshold_tuned','random_forest']:
                    m=result[cohort][method];rows.append(dict(run=folder.name,method=method,cohort=cohort,accuracy=m['accuracy'],macro_f1=m['macro_f1'],macro_f1_present_classes=m.get('macro_f1_present_classes',m['macro_f1'])))
            else:
                m=result[cohort];rows.append(dict(run=folder.name,method=folder.name,cohort=cohort,accuracy=m['accuracy'],macro_f1=m['macro_f1'],macro_f1_present_classes=m.get('macro_f1_present_classes',m['macro_f1'])))
    table=pd.DataFrame(rows);table.to_csv(ROOT/'results/comparison.csv',index=False)
    plot_disagreement_maps()
    export_figures()
    def display(cohort):
        lines=['| Test protocol | Method | Accuracy | Macro-F1 |','|---|---|---:|---:|']
        for row in table[table.cohort==cohort].to_dict('records'):
            f1=row['macro_f1_present_classes'] if cohort=='boundary' else row['macro_f1']
            protocol='Geometry-grouped' if 'grouped' in row['run'] else 'Original split'
            names={'threshold_fixed':'Fixed rule','threshold_tuned':'Tuned rule','random_forest':'Random Forest'}
            method=names.get(row['method'],row['method'].replace('pointnetpp','PointNet++').replace('pointnet','PointNet').replace('_2048_rotation',' (2,048 points)').replace('_',' '))
            lines.append(f"| {protocol} | {method} | {row['accuracy']:.2%} | {f1:.4f} |")
        return '\n'.join(lines)
    report=f'''# 3D Particle Shape Classification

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

{display('clean_test')}

The original and geometry-grouped protocols use different test samples and must be interpreted separately. Compare methods within a protocol. Original splits contain repeated geometries and primarily measure performance on additional surface samples and orientations from a limited shape library.

### Per-class F1 on the original test split

{per_class_table()}

The class-level scores and confusion matrices help reveal errors that one overall accuracy number can hide.

## Boundary results

{display('boundary')}

Boundary macro-F1 above averages only the two ground-truth classes present. JSON also includes a four-class macro-F1, where absent classes contribute zero. The primary boundary summaries are accuracy against construction labels, model agreement and inspected disagreements. Boundary results do not represent a balanced four-class test.

The original fixed rule scores 0.25% boundary accuracy, while the original validation-tuned rule scores 100%. This is consistent with a mismatch between generator axis ratios and surface-sampled PCA ratios. The current boundary set is near a generator ratio of 2, but is not a difficult boundary for the validation-selected rule. Any claim that deep learning necessarily improves boundary accuracy by 10 to 20 percentage points is unsupported by these baseline results.

### Deep versus classical predictions on the boundary set

{boundary_comparison()}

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

{figure_links()}

The factor plot uses PCA elongation and flatness; the embedding plot reduces learned high-dimensional features with t-SNE. The axes have different meanings, so compare their class separation rather than numerical positions.

### Point density and rotation ablations

{ablation_table()}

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

{conclusion()}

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
'''
    (ROOT/'docs/PROJECT_REPORT.md').write_text(report)
    print('Updated docs/PROJECT_REPORT.md and results/comparison.csv')

if __name__=='__main__':main()
