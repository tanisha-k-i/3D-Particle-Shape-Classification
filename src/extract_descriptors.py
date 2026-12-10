"""Extract measured descriptors on original voxel geometry, with a resumable CSV cache."""
import argparse
import hashlib
import numpy as np
import pandas as pd
import trimesh
from skimage.measure import marching_cubes
from experiment_common import ROOT

def extract(row):
    volume = np.load(ROOT / row['volume_file'])
    points = np.load(ROOT / row['pointcloud_file'])
    vertices, faces, _, _ = marching_cubes(volume, level=.5)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    area = float(mesh.area)
    # Mesh volume and surface area are from the same unnormalised surface.
    mesh_volume = abs(float(mesh.volume))
    axes = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(points.T)), 1e-15))[::-1]
    return dict(sample_id=row['sample_id'], sphericity=float(np.pi**(1/3)*(6*mesh_volume)**(2/3)/area),
                volume=mesh_volume, voxel_volume=int(volume.sum()), surface_area=area,
                pca_major=axes[0], pca_middle=axes[1], pca_minor=axes[2],
                elongation=axes[0]/axes[1], flatness=axes[1]/axes[2], aspect_ratio_pca=axes[0]/axes[2],
                geometry_hash=hashlib.sha256(volume.tobytes()).hexdigest())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['full','boundary'])
    args=parser.parse_args()
    for dataset in args.datasets:
        metadata=pd.read_csv(ROOT/'data'/dataset/'metadata.csv')
        output=ROOT/'data'/dataset/'descriptors.csv'
        cached=pd.read_csv(output).to_dict('records') if output.exists() else []
        seen={r['sample_id'] for r in cached}
        pending=metadata[~metadata.sample_id.isin(seen)]
        for i,row in enumerate(pending.to_dict('records'),1):
            cached.append(extract(row))
            if i%200==0:
                pd.DataFrame(cached).to_csv(output,index=False)
                print(dataset, len(cached),'/',len(metadata),flush=True)
        pd.DataFrame(cached).to_csv(output,index=False)
        print('Saved',output,flush=True)

if __name__=='__main__': main()
