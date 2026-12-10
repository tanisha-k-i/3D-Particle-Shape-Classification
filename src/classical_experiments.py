"""Validation-selected classical baselines and held-out evaluation."""
import joblib
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score,accuracy_score
from experiment_common import ROOT, CLASSES, FEATURES, metrics, rule_predict, save_json

def load(name,metadata=None):
    source=pd.read_csv(ROOT/metadata if metadata else ROOT/'data'/name/'metadata.csv')
    source=source.drop(columns=['geometry_hash'],errors='ignore')
    return source.merge(pd.read_csv(ROOT/'data'/name/'descriptors.csv'),on='sample_id',validate='one_to_one')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--metadata');parser.add_argument('--output',default='classical');args=parser.parse_args()
    out=ROOT/'results'/args.output;out.mkdir(parents=True,exist_ok=True)
    full,boundary=load('full',args.metadata),load('boundary')
    train=full[full.split=='train']; val=full[full.split=='validation']; test=full[full.split=='test']
    sweep=[]
    for ratio in np.linspace(1.3,2.5,25):
        for sphere in np.linspace(.8,.96,17):
            pred=rule_predict(val,ratio,ratio,sphere)
            sweep.append(dict(ratio_threshold=float(ratio),sphericity_threshold=float(sphere),validation_accuracy=float(accuracy_score(val['class'],pred)),validation_macro_f1=float(f1_score(val['class'],pred,labels=CLASSES,average='macro',zero_division=0))))
    sweep=pd.DataFrame(sweep);sweep.to_csv(out/'threshold_sweep.csv',index=False)
    best=sweep.sort_values('validation_macro_f1',ascending=False,kind='stable').iloc[0]
    params=dict(elongation=float(best.ratio_threshold),flatness=float(best.ratio_threshold),sphericity=float(best.sphericity_threshold))
    model=make_pipeline(StandardScaler(),RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42,n_jobs=-1))
    model.fit(train[FEATURES],train['class'])
    (ROOT/'models').mkdir(exist_ok=True);joblib.dump(model,ROOT/'models'/f'{args.output}_random_forest.joblib')
    save_json(out/'thresholds.json',params)
    summary={}
    for name,frame in [('clean_test',test),('boundary',boundary)]:
        frame=frame.copy()
        frame['threshold_fixed']=rule_predict(frame)
        frame['threshold_tuned']=rule_predict(frame,**params)
        frame['random_forest']=model.predict(frame[FEATURES])
        summary[name]={m:metrics(frame['class'],frame[m]) for m in ['threshold_fixed','threshold_tuned','random_forest']}
        summary[name]['threshold_rf_agreement']=float(np.mean(frame.threshold_tuned==frame.random_forest))
        frame.to_csv(out/f'{name}_predictions.csv',index=False)
        for method in ['threshold_fixed','threshold_tuned','random_forest']:
            fig,ax=plt.subplots(figsize=(6,5)); mat=np.array(summary[name][method]['confusion_matrix']);im=ax.imshow(mat,cmap='Blues')
            ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=f'{name}: {method}')
            for i in range(4):
                for j in range(4):ax.text(j,i,str(mat[i,j]),ha='center',va='center')
            fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f'{name}_{method}_confusion.png',dpi=150);plt.close(fig)
    save_json(out/'metrics.json',summary)
    curve=sweep.groupby('ratio_threshold').validation_macro_f1.max()
    accuracy=sweep.groupby('ratio_threshold').validation_accuracy.max()
    fig,ax=plt.subplots();ax.plot(curve.index,curve.values,marker='o',label='Macro-F1');ax.plot(accuracy.index,accuracy.values,ls='--',label='Accuracy');ax.set(xlabel='PCA ratio threshold',ylabel='Validation score',title='Threshold sensitivity (sphericity selected on validation)');ax.legend();fig.tight_layout();fig.savefig(out/'threshold_sensitivity.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots()
    for cls in CLASSES:
        f=test[test['class']==cls];ax.scatter(f.elongation,f.flatness,s=9,alpha=.5,label=cls)
    ax.axvline(params['elongation'],color='k',ls='--');ax.axhline(params['flatness'],color='k',ls='--');ax.set(xlabel='PCA major / middle',ylabel='PCA middle / minor',title='Clean test shape-factor space');ax.legend();fig.tight_layout();fig.savefig(out/'shape_factor_space.png',dpi=150);plt.close(fig)
    # Identical voxel geometry can appear with different rotations and surface samples.
    hashes=train.geometry_hash.unique()
    audit={'unique_geometries':int(full.geometry_hash.nunique()),'unique_geometries_per_class':full.groupby('class').geometry_hash.nunique().to_dict(),'total_samples':len(full),'test_geometries_also_in_training':int(test.geometry_hash.isin(hashes).sum()),'boundary_geometries_also_in_training':int(boundary.geometry_hash.isin(hashes).sum())}
    save_json(out/'geometry_overlap.json',audit)
    boundary=pd.read_csv(out/'boundary_predictions.csv')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,col in zip(axes,['class','threshold_tuned','random_forest']):
        for cls in CLASSES:
            f=boundary[boundary[col]==cls];ax.scatter(f.elongation,f.flatness,s=9,alpha=.5,label=cls)
        ax.axvline(params['elongation'],color='k',ls='--');ax.axhline(params['flatness'],color='k',ls='--')
        ax.set(title=col,xlabel='PCA major / middle',ylabel='PCA middle / minor')
    axes[0].legend();fig.tight_layout();fig.savefig(out/'boundary_shape_space.png',dpi=150);plt.close(fig)
    examples=boundary[boundary.threshold_tuned!=boundary.random_forest].groupby('class',group_keys=False).head(3)
    if len(examples):
        fig=plt.figure(figsize=(12,6))
        for i,row in enumerate(examples.to_dict('records')):
            ax=fig.add_subplot(2,3,i+1,projection='3d');points=np.load(ROOT/row['pointcloud_file']);ax.scatter(*points.T,s=.6)
            ax.set_title(f"True: {row['class']}\nTuned rule: {row['threshold_tuned']}\nRF: {row['random_forest']}",fontsize=9);ax.set_axis_off();ax.set_box_aspect((1,1,1))
        fig.tight_layout();fig.savefig(out/'boundary_disagreement_examples.png',dpi=150);plt.close(fig)
    print({cohort:{method:round(summary[cohort][method]['accuracy'],5) for method in ['threshold_fixed','threshold_tuned','random_forest']} for cohort in ['clean_test','boundary']},flush=True);print('Geometry audit:',audit,flush=True)

if __name__=='__main__':main()
