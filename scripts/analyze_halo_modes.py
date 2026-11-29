#!/usr/bin/env python3
"""Offline verification and analysis of the original Lebanon–Frankfurt halo experiment."""
import csv
import hashlib
import itertools
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'results/raw/halo_modes_500steps'
OUT = ROOT / 'results/analysis/halo_modes'
PLOTS = ROOT / 'plots/halo_modes'
MODES = ('blocking', 'nonblocking', 'overlap')
CONFIGS = [(n,4,p,d) for n in (2048,8192) for p in ('slot','node') for d in ('strips','blocks')] + [(8192,8,p,'blocks') for p in ('node','slot')] + [(8192,10,'slot',d) for d in ('strips','blocks')]
HOSTS = {'Vito':'master','heat-worker-1':'worker1','heat-worker-2':'worker2'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def near(a,b):
    return math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)

def config(r):
    return int(r['N']),int(r['P']),r['placement'],r['decomp']

def validate():
    meta=json.loads((RAW/'experiment_metadata.json').read_text())
    require(meta['source_commit']=='2f6d8965e1c06a3dfafdcced7a5a950944ad25a0','Unexpected source revision')
    require(hashlib.sha256((ROOT/'scripts/benchmark_halo_modes.py').read_bytes()).hexdigest()==meta['script_sha256'],'Benchmark script hash mismatch')
    require(len(meta['remote_binary_sha256'])==2 and all(x==meta['local_binary_sha256'] for x in meta['remote_binary_sha256'].values()),'Recorded binary fingerprints differ')
    mappings={}; current=None
    for line in (ROOT/'results/predictions/rank_placement.txt').read_text().splitlines():
        h=re.fullmatch(r'placement=(node|slot) P=(\d+)',line.strip())
        if h:
            current=(h[1],int(h[2])); mappings[current]={}; continue
        m=re.search(r'\[\d+,(\d+)\]<stdout>:(\S+)',line)
        if m and current: mappings[current][int(m[1])]=HOSTS[m[2]]
    require(len(mappings)==20,'Missing placement records')
    preds={config(r):r for r in read(ROOT/'results/predictions/strong_scaling_predictions.csv')}
    require(len(preds)==120,'Missing topology predictions')
    expected={(*c,m,i) for c,m,i in itertools.product(CONFIGS,MODES,range(1,4))}
    rows=read(RAW/'measurements.csv'); seen=set(); logs=set()
    for r in rows:
        n,p,place,dec=config(r); mode=r['halo']; rep=int(r['repetition']); k=(n,p,place,dec,mode,rep)
        require(k in expected and k not in seen,f'Duplicate or unexpected run {k}'); seen.add(k)
        name=f'N{n}_P{p:02d}_{place}_{dec}_{mode}_rep{rep}.txt'; logs.add(name)
        content=(RAW/name).read_text()
        matches=re.findall(r'BENCH_RANK=(\d+)\s+BENCH_HOST=(\S+)',content)
        mapping={int(a):HOSTS[b] for a,b in matches}
        require(len(matches)==p and mapping==mappings[place,p],f'Rank mapping mismatch {name}')
        require(r['rank_mapping']==';'.join(mapping[i] for i in range(p)),f'CSV rank mapping mismatch {name}')
        summaries=re.findall(r'\bdecomp=(?:strips|blocks)\b[^\n]*',content)
        require(len(summaries)==1,f'Solver summary count {name}')
        fields=dict(x.split('=',1) for x in summaries[0].split() if '=' in x)
        for key,val in {'N':str(n),'P':str(p),'decomp':dec,'halo':mode,'case':'2','steps':'500','gathered':'0'}.items():
            require(fields[key]==val and (key=='gathered' or r[key]==val),f'Parameter {key}: {name}')
        require(near(fields['r'],.24) and near(r['r'],.24) and near(fields['t_final'],500*.24/n**2),f'Timestep mismatch {name}')
        px,py=int(fields.get('px',1)),int(fields.get('py',p)); pred=preds[n,p,place,dec]
        require(px*py==p and px==int(r['px'])==int(pred['px']) and py==int(r['py'])==int(pred['py']),f'Topology mismatch {name}')
        for key in ('t_total','t_comp','t_comm','t_comp_slowest','t_comm_slowest'):
            val=float(r[key]); require(math.isfinite(val) and val>=0 and near(val,fields[key]),f'Timing {key}: {name}')
        t,comp,comm=map(lambda x:float(r[x]),('t_total','t_comp_slowest','t_comm_slowest'))
        require(t>0 and comp+comm<=t+max(1e-9,t*1e-9),f'Invalid timing sum {name}')
        require(0<=float(r['communication_percent'])<=100 and near(r['communication_percent'],100*comm/t),f'Communication share {name}')
        rank=int(r['slowest_rank']); require(rank==int(fields['slowest_rank']) and rank in mapping and r['slowest_machine']==mapping[rank],f'Slowest rank {name}')
    require(seen==expected and len(rows)==108,'Missing runs')
    require(logs=={p.name for p in RAW.glob('N*_rep*.txt')},'Raw log inventory mismatch')
    require(not list(RAW.glob('*.partial')),'Partial logs remain')
    print('PASS: 108 CSV rows and raw logs; topology, rank mapping, parameters, timings and recorded provenance validated')
    return rows

def analyze(rows):
    OUT.mkdir(parents=True,exist_ok=True); PLOTS.mkdir(parents=True,exist_ok=True)
    serial=defaultdict(list)
    for r in read(ROOT/'results/raw/serial_master_20261128T231710718077Z/measurements.csv'):
        serial[int(r['N'])].append(float(r['t_total']))
    require(all(len(serial[n])==3 for n in (2048,8192)),'Missing serial references')
    serial={n:median(v) for n,v in serial.items()}
    groups=defaultdict(list)
    for r in rows: groups[(*config(r),r['halo'])].append(r)
    summary=[]; comparisons=[]; lookup={}
    for c in CONFIGS:
        n,p,place,dec=c
        base={'N':n,'P':p,'placement':place,'decomp':dec}
        for mode in MODES:
            group=groups[(*c,mode)]; ts=[float(r['t_total']) for r in group]
            s={**base,'halo':mode,'repetitions':len(ts),'median_seconds':median(ts),'min_seconds':min(ts),'max_seconds':max(ts),'median_comm_percent':median(float(r['communication_percent']) for r in group),'median_exposed_comm_seconds':median(float(r['t_comm_slowest']) for r in group),'median_comp_seconds':median(float(r['t_comp_slowest']) for r in group),'serial_reference_seconds':serial[n],'speedup_vs_historical_serial':serial[n]/median(ts)}
            summary.append(s); lookup[(*c,mode)]=s
        b,nb,o=[lookup[(*c,m)] for m in MODES]; bt,nt,ot=[x['median_seconds'] for x in (b,nb,o)]
        comparisons.append({**base,'blocking_seconds':bt,'nonblocking_seconds':nt,'overlap_seconds':ot,'nonblocking_speedup':bt/nt,'overlap_speedup':bt/ot,'overlap_vs_nonblocking':nt/ot,'nonblocking_reduction_percent':100*(1-nt/bt),'overlap_reduction_percent':100*(1-ot/bt),'nonblocking_all_faster_than_blocking':nb['max_seconds']<b['min_seconds'],'overlap_all_faster_than_blocking':o['max_seconds']<b['min_seconds'],'overlap_all_faster_than_nonblocking':o['max_seconds']<nb['min_seconds']})
    write(OUT/'mode_summary.csv',summary); write(OUT/'mode_comparisons.csv',comparisons)
    labels=[f'{n} / P{p} / {place} / {dec}' for n,p,place,dec in CONFIGS]; xs=list(range(len(labels)))
    def plot(filename,ylabel,title,values,log=False,errors=False):
        fig,ax=plt.subplots(figsize=(13,6.5)); width=.25
        for j,m in enumerate(MODES):
            ys=[values(lookup[(*c,m)],c) for c in CONFIGS]
            err=None
            if errors:
                err=[[y-lookup[(*c,m)]['min_seconds'] for y,c in zip(ys,CONFIGS)],[lookup[(*c,m)]['max_seconds']-y for y,c in zip(ys,CONFIGS)]]
            ax.bar([x+(j-1)*width for x in xs],ys,width,label=m,yerr=err,capsize=2)
        if log: ax.set_yscale('log')
        ax.set_xticks(xs,labels,rotation=38,ha='right'); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(PLOTS/filename,dpi=170); plt.close(fig)
    plot('runtime.png','Time (s, log scale)','Halo modes: median runtime and min–max range',lambda s,c:s['median_seconds'],log=True,errors=True)
    plot('speedup.png','Speedup relative to fresh blocking','Optimization speedup (ratio of medians)',lambda s,c:lookup[(*c,'blocking')]['median_seconds']/s['median_seconds'])
    plot('communication_share.png','Exposed communication (%)','Median communication share of slowest rank',lambda s,c:s['median_comm_percent'])
    plot('historical_serial_speedup.png','Speedup relative to historical master serial','Cross-session serial reference (not a fresh control)',lambda s,c:s['speedup_vs_historical_serial'])
    best=max(comparisons,key=lambda r:r['overlap_speedup']); fastest=min([s for s in summary if s['N']==8192],key=lambda s:s['median_seconds'])
    totals={m:sum(float(r['t_total']) for r in rows if r['halo']==m) for m in MODES}
    lines=['# Halo optimization analysis: original Lebanon–Frankfurt cluster','', 'Case 2, 500 steps, r=0.24; three repetitions per mode/configuration. The fresh blocking mode is the optimization control. Historical serial is a secondary cross-session reference.','',f"Maximum overlap speedup: {best['overlap_speedup']:.4f}x (N={best['N']}, P={best['P']}, {best['placement']}, {best['decomp']}); reduction {best['overlap_reduction_percent']:.2f}%.",f"Fastest N=8192 configuration: {fastest['median_seconds']:.6f}s, P={fastest['P']}, {fastest['placement']}, {fastest['decomp']}, {fastest['halo']}; historical serial speedup {fastest['speedup_vs_historical_serial']:.4f}x.",f"Overlap median faster than blocking in {sum(r['overlap_speedup']>1 for r in comparisons)}/12 configurations; non-overlapping min–max ranges in {sum(r['overlap_all_faster_than_blocking'] for r in comparisons)}/12.",f"Nonblocking median faster than blocking in {sum(r['nonblocking_speedup']>1 for r in comparisons)}/12.",f"Aggregate measured stepping runtime: {sum(totals.values()):.2f}s; "+', '.join(f'{m}: {v:.2f}s' for m,v in totals.items())+'.','', 'Interpretation: concurrent exchanges reduce sequential communication dependencies; interior work can hide some waiting. This is consistent with the timings, not a direct MPI trace. Exposed communication includes posting/waiting in overlap mode, not the entire lifetime of requests. It includes synchronization delay and is not a measure of bytes sent or pure network transfer. Median timing components need not sum to median total. Three runs support descriptive comparisons, not formal statistical significance. Hardware, rank placement, and network conditions may change the gains. No new MPI runs were executed by this offline analysis. Recorded binary and source fingerprints were checked for internal consistency only; live binaries/source files were not independently rehashed here.','']
    (OUT/'findings.md').write_text('\n'.join(lines))
    print(f"Maximum overlap speedup: {best['overlap_speedup']:.4f}x; total solver time: {sum(totals.values()):.2f}s")
    print('Wrote 4 plots, 2 CSV tables and findings.md')

if __name__=='__main__':
    analyze(validate())
