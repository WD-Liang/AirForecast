"""Reproduce numeric results and, optionally, the paper's plots."""
import argparse
from pathlib import Path
import subprocess
import sys
p=argparse.ArgumentParser()
p.add_argument('--plots',action='store_true',help='also draw the analytical figures with a CJK font')
p.add_argument('--cached',action='store_true',help='recompute evaluation from supplied predictions')
args=p.parse_args()
root=Path(__file__).resolve().parent
tasks=[] if args.cached else ['train','select_sites','budget','outage','sparse_alarm','enumerate_sites']
tasks+=['evaluate','extremes','distribution','compare']
if args.plots: tasks.append('figures')
for name in tasks:
    print('Running',name,flush=True)
    subprocess.run([sys.executable,str(root/(name+'.py'))],cwd=root,check=True)
print('Results saved to',root/'results')
