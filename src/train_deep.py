"""Reproducible deep training; boundary data is excluded from model selection."""
import argparse
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score
from experiment_common import ROOT, CLASSES, save_json
from pointnet_models import build_model

class ParticleDataset(Dataset):
    def __init__(self,frame,points=2048,augment=False,rotation=True):
        self.rows=frame.to_dict('records');self.points=points;self.augment=augment;self.rotation=rotation
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];x=np.load(ROOT/row['pointcloud_file'])
        rng=np.random if self.augment else np.random.default_rng(index+1729)
        x=x[rng.choice(len(x),self.points,replace=self.points>len(x))].copy()
        if self.augment:
            if self.rotation:
                # QR factorisation of Gaussian matrix yields a uniform proper rotation.
                q,r=np.linalg.qr(rng.normal(size=(3,3)));q=q@np.diag(np.sign(np.diag(r)))
                if np.linalg.det(q)<0:q[:,0]*=-1
                x=x@q
            x+=np.clip(rng.normal(0,.005,x.shape),-.02,.02)
        return torch.tensor(x,dtype=torch.float32),CLASSES.index(row['class'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=['pointnet','pointnetpp'],required=True)
    p.add_argument('--points',type=int,default=2048);p.add_argument('--epochs',type=int,default=150)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--patience',type=int,default=20)
    p.add_argument('--no-rotation',action='store_true');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='auto');p.add_argument('--run-name');p.add_argument('--limit-per-class',type=int)
    p.add_argument('--metadata',default='data/full/metadata.csv')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.set_num_threads(4)
    device=('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if args.device=='auto' else args.device
    frame=pd.read_csv(ROOT/args.metadata);train=frame[frame.split=='train'];val=frame[frame.split=='validation']
    if args.limit_per_class:
        train=train.groupby('class',group_keys=False).head(args.limit_per_class);val=val.groupby('class',group_keys=False).head(max(2,args.limit_per_class//5))
    generator=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(ParticleDataset(train,args.points,True,not args.no_rotation),batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0)
    val_loader=DataLoader(ParticleDataset(val,args.points),batch_size=args.batch_size,num_workers=0)
    model=build_model(args.model).to(device);optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',patience=7,factor=.5)
    loss_fn=nn.CrossEntropyLoss(label_smoothing=.1)
    run=args.run_name or f'{args.model}_{args.points}_{"no_rotation" if args.no_rotation else "rotation"}'
    out=ROOT/'results'/run;out.mkdir(parents=True,exist_ok=True);checkpoint=ROOT/'models'/f'{run}.pt';checkpoint.parent.mkdir(exist_ok=True)
    config=vars(args)|dict(device=device,parameters=sum(p.numel() for p in model.parameters()),training_samples=len(train),validation_samples=len(val))
    save_json(out/'config.json',config);best=-1.;stale=0;history=[];start_epoch=1
    last=out/'last_checkpoint.pt'
    if args.resume and last.exists():
        state=torch.load(last,map_location=device,weights_only=False)
        for key in ['model','points','no_rotation','metadata','limit_per_class','seed']:
            if state['config'][key]!=config[key]:raise ValueError(f'Resume configuration changed: {key}')
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        best=state['best'];stale=state['stale'];history=state['history'];start_epoch=state['epoch']+1
        torch.set_rng_state(state['torch_rng'].cpu());np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng']);generator.set_state(state['loader_rng'].cpu())
    for epoch in range(start_epoch,args.epochs+1):
        start=time.time();model.train();total=0.
        for batch,(x,y) in enumerate(train_loader,1):
            x,y=x.to(device),y.to(device);optimizer.zero_grad();logits,_,reg=model(x)
            loss=loss_fn(logits,y)+.001*reg;loss.backward();optimizer.step();total+=loss.item()*len(y)
            if batch%25==0:print(run,'epoch',epoch,'batch',batch,'/',len(train_loader),'loss',round(loss.item(),4),flush=True)
        model.eval();truth=[];pred=[]
        with torch.no_grad():
            for x,y in val_loader:
                logits,_,_=model(x.to(device));truth.extend(y.tolist());pred.extend(logits.argmax(1).cpu().tolist())
        score=float(f1_score(truth,pred,labels=range(4),average='macro',zero_division=0));scheduler.step(score)
        history.append(dict(epoch=epoch,train_loss=total/len(train),validation_macro_f1=score,seconds=time.time()-start))
        pd.DataFrame(history).to_csv(out/'history.csv',index=False)
        if score>best:
            best=score;stale=0;torch.save(dict(model=model.state_dict(),config=config,epoch=epoch,validation_macro_f1=score),checkpoint)
        else:stale+=1
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),config=config,
                        epoch=epoch,best=best,stale=stale,history=history,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
                        python_rng=random.getstate(),loader_rng=generator.get_state()),last)
        print(run,history[-1],flush=True)
        if stale>=args.patience:break
    save_json(out/'training_complete.json',dict(best_validation_macro_f1=best,epochs_completed=len(history),checkpoint=str(checkpoint)))

if __name__=='__main__':main()
