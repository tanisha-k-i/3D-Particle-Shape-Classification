"""Run main deep models followed by density/rotation ablations, with resumable completed runs."""
import argparse
import subprocess
import sys
import os
from experiment_common import ROOT,save_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--epochs',type=int,default=150);parser.add_argument('--device',default='auto');parser.add_argument('--main-only',action='store_true');args=parser.parse_args()
    runs=[('pointnet',2048,False),('pointnetpp',2048,False)]
    if not args.main_only:
        runs += [(m,n,False) for m in ['pointnet','pointnetpp'] for n in [512,1024]]
        runs += [(m,2048,True) for m in ['pointnet','pointnetpp']]
    runs=[(model,points,no_rotation,False) for model,points,no_rotation in runs]
    if not args.main_only:runs += [(m,2048,False,True) for m in ['pointnet','pointnetpp']]
    for index,(model,points,no_rotation,grouped) in enumerate(runs):
        name=f'{model}_{points}_{"no_rotation" if no_rotation else "rotation"}'+('_grouped' if grouped else '')
        save_json(ROOT/'results/suite_status.json',dict(status='running',run=name,run_index=index+1,total_runs=len(runs),pid=os.getpid()))
        if not (ROOT/'results'/name/'training_complete.json').exists():
            cmd=[sys.executable,str(ROOT/'src/train_deep.py'),'--model',model,'--points',str(points),'--epochs',str(args.epochs),'--device',args.device,'--resume']
            if no_rotation:cmd.append('--no-rotation')
            if grouped:cmd += ['--metadata','data/splits/geometry_grouped.csv','--run-name',name]
            subprocess.run(cmd,check=True)
        if not (ROOT/'results'/name/'metrics.json').exists():
            subprocess.run([sys.executable,str(ROOT/'src/evaluate_deep.py'),str(ROOT/'models'/f'{name}.pt')],check=True)
        subprocess.run([sys.executable,str(ROOT/'src/build_report.py')],check=True)
    save_json(ROOT/'results/suite_status.json',dict(status='complete',total_runs=len(runs)))
    subprocess.run([sys.executable,str(ROOT/'src/build_report.py')],check=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        save_json(ROOT/'results/suite_status.json',dict(status='failed',error=str(error)))
        raise
