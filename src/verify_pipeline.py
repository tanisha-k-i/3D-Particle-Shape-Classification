"""Meaningful geometry, invariance, grouping, and gradient checks."""
import numpy as np
import pandas as pd
import torch
from pointnet_models import build_model,SetAbstraction
from experiment_common import ROOT,rule_predict
from extract_descriptors import extract
from train_deep import ParticleDataset

def main():
    torch.set_num_threads(2);torch.manual_seed(42)
    frame=pd.read_csv(ROOT/'data/full/metadata.csv')
    row=frame.iloc[0].to_dict();desc=extract(row)
    assert .85<desc['sphericity']<=1.01
    assert abs(desc['elongation']-1)<.15 and abs(desc['flatness']-1)<.15
    dataset=ParticleDataset(frame.head(3),512)
    assert torch.equal(dataset[0][0],dataset[0][0])
    x=torch.stack([dataset[i][0] for i in range(2)])
    for name in ['pointnet','pointnetpp']:
        model=build_model(name);model.eval()
        logits,emb,reg=model(x);permuted=model(x[:,torch.randperm(x.shape[1])])[0]
        assert logits.shape==(2,4) and emb.shape==(2,1024)
        assert torch.allclose(logits,permuted,atol=1e-4),name
        model.train();out=model(x);loss=torch.nn.functional.cross_entropy(out[0],torch.tensor([0,1]))+.001*out[2]
        loss.backward();assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        print(name,'forward, permutation invariance, finite backward: PASS',flush=True)
    boundary=pd.DataFrame({'elongation':[2.1,1.,1.,1.],'flatness':[1.,2.1,1.,1.],'sphericity':[.8,.8,.95,.8]})
    assert list(rule_predict(boundary))==['elongated','platy','spherical','angular']
    grouped=pd.read_csv(ROOT/'data/splits/geometry_grouped.csv')
    assert grouped.groupby('geometry_hash').split.nunique().max()==1
    print('Descriptor geometry, deterministic validation sampling, rules, grouped split: PASS')

if __name__=='__main__':main()
