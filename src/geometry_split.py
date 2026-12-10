"""Additional split with no exact voxel geometry shared across main splits."""
import numpy as np
import pandas as pd
from experiment_common import ROOT,CLASSES,save_json

def main():
    frame=pd.read_csv(ROOT/'data/full/metadata.csv').merge(pd.read_csv(ROOT/'data/full/descriptors.csv')[['sample_id','geometry_hash']],on='sample_id')
    rng=np.random.default_rng(42);frame['original_split']=frame['split']
    for cls in CLASSES:
        groups=np.array(frame.loc[frame['class']==cls,'geometry_hash'].unique());rng.shuffle(groups)
        a=max(1,int(.7*len(groups)));b=max(a+1,int(.85*len(groups)))
        mapping={g:('train' if i<a else 'validation' if i<b else 'test') for i,g in enumerate(groups)}
        mask=frame['class']==cls;frame.loc[mask,'split']=frame.loc[mask,'geometry_hash'].map(mapping)
    assert frame.groupby('geometry_hash').split.nunique().max()==1
    path=ROOT/'data/splits/geometry_grouped.csv';frame.to_csv(path,index=False)
    save_json(ROOT/'results/geometry_grouped_split.json',{'seed':42,'method':'70/15/15 of unique voxel hashes within each class; sample counts need not be balanced', 'counts':frame.groupby(['split','class']).size().unstack(fill_value=0).to_dict(),'exact_geometry_overlap':0})
    print(frame.groupby(['split','class']).size())

if __name__=='__main__':main()
