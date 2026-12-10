"""Held-out metrics, feature embedding and disagreement plots for saved checkpoints."""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from experiment_common import ROOT,CLASSES,metrics,save_json
from pointnet_models import build_model
from train_deep import ParticleDataset

def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('--device',default='cpu');p.add_argument('--limit-per-class',type=int);args=p.parse_args()
    torch.set_num_threads(4)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False);config=checkpoint['config']
    model=build_model(config['model']);model.load_state_dict(checkpoint['model']);model.to(args.device).eval()
    out=ROOT/'results'/Path(args.checkpoint).stem;out.mkdir(parents=True,exist_ok=True)
    summary={}
    for name in ['clean_test','boundary']:
        frame=pd.read_csv(ROOT/(config.get('metadata','data/full/metadata.csv') if name=='clean_test' else 'data/boundary/metadata.csv'))
        if name=='clean_test':frame=frame[frame.split=='test']
        if args.limit_per_class:frame=frame.groupby('class',group_keys=False).head(args.limit_per_class)
        frame=frame.reset_index(drop=True);pred=[];embeddings=[];rotated_predictions=[];rng=np.random.default_rng(2026)
        with torch.no_grad():
            for x,_ in DataLoader(ParticleDataset(frame,config['points']),batch_size=16):
                logits,embedding,_=model(x.to(args.device));pred.extend(logits.argmax(1).cpu().tolist());embeddings.append(embedding.cpu().numpy())
                matrices=[]
                for _ in range(len(x)):
                    q,r=np.linalg.qr(rng.normal(size=(3,3)));q=q@np.diag(np.sign(np.diag(r)))
                    if np.linalg.det(q)<0:q[:,0]*=-1
                    matrices.append(q)
                rotated=torch.bmm(x,torch.tensor(np.array(matrices),dtype=x.dtype))
                rotated_predictions.extend(model(rotated.to(args.device))[0].argmax(1).cpu().tolist())
        frame['deep_prediction']=[CLASSES[i] for i in pred];summary[name]=metrics(frame['class'],frame.deep_prediction)
        frame['rotated_prediction']=[CLASSES[i] for i in rotated_predictions]
        summary[name]['fresh_rotation']=metrics(frame['class'],frame.rotated_prediction)
        classical_folder='classical_grouped' if config.get('metadata','').endswith('geometry_grouped.csv') else 'classical'
        classical=ROOT/'results'/classical_folder/f'{name}_predictions.csv'
        if classical.exists():
            frame=frame.merge(pd.read_csv(classical)[['sample_id','threshold_fixed','threshold_tuned','random_forest','elongation','flatness']],on='sample_id',validate='one_to_one',how='left')
            for method in ['threshold_fixed','threshold_tuned','random_forest']:
                summary[name][f'agreement_with_{method}']=float(np.mean(frame.deep_prediction==frame[method]))
            frame['disagreement']=frame.deep_prediction!=frame.threshold_tuned
            if name=='boundary':
                fig,axes=plt.subplots(1,3,figsize=(14,4))
                for ax,column in zip(axes,['class','deep_prediction','threshold_tuned']):
                    for cls in CLASSES:
                        f=frame[frame[column]==cls];ax.scatter(f.elongation,f.flatness,s=8,alpha=.5,label=cls)
                    ax.set(title=column,xlabel='Elongation',ylabel='Flatness')
                axes[0].legend();fig.tight_layout();fig.savefig(out/'boundary_shape_space.png',dpi=150);plt.close(fig)
                examples=frame[frame.disagreement].head(8)
                if len(examples):
                    fig=plt.figure(figsize=(12,3*((len(examples)+3)//4)))
                    for i,row in enumerate(examples.to_dict('records')):
                        ax=fig.add_subplot((len(examples)+3)//4,4,i+1,projection='3d');x=np.load(ROOT/row['pointcloud_file']);ax.scatter(*x.T,s=.5)
                        ax.set_title(f"True: {row['class']}\nDeep: {row['deep_prediction']}\nRule: {row['threshold_tuned']}",fontsize=8);ax.set_axis_off();ax.set_box_aspect((1,1,1))
                    fig.tight_layout();fig.savefig(out/'boundary_disagreement_examples.png',dpi=150);plt.close(fig)
        frame.to_csv(out/f'{name}_predictions.csv',index=False)
        embedding=np.concatenate(embeddings);np.save(out/f'{name}_embeddings.npy',embedding)
        if name=='clean_test':
            xy=TSNE(n_components=2,perplexity=min(30,len(embedding)-1),init='pca',learning_rate='auto',random_state=42).fit_transform(embedding)
            fig,ax=plt.subplots()
            for cls in CLASSES:
                mask=frame['class']==cls;ax.scatter(xy[mask,0],xy[mask,1],s=8,label=cls,alpha=.6)
            ax.legend();ax.set_title(f"{config['model']} clean-test feature t-SNE");fig.tight_layout();fig.savefig(out/'embedding_tsne.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,5));matrix=summary[name]['confusion_matrix'];ax.imshow(matrix,cmap='Blues')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='True',title=name)
        for i in range(4):
            for j in range(4):ax.text(j,i,str(matrix[i][j]),ha='center',va='center')
        fig.tight_layout();fig.savefig(out/f'{name}_confusion.png',dpi=150);plt.close(fig)
    save_json(out/'metrics.json',summary);print(summary)

from pathlib import Path
if __name__=='__main__':main()
