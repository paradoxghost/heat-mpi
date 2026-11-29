#!/usr/bin/env python3
"""Reproduce the November 29 hardware characterization from frozen inputs; no benchmarks."""
import argparse
import csv
import hashlib
import math
import re
from pathlib import Path
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NODES = {'Vito': (1,2,4), 'heat-master': (1,2,4), 'heat-worker-1': (1,2), 'heat-worker-2': (1,2,4)}
KERNELS = {'Copy':16,'Scale':16,'Add':24,'Triad':24}
MACHINES = {'Vito':'master','heat-master':'master','heat-worker-1':'worker1','heat-worker-2':'worker2'}
GRIDS = (512,2048,8192)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(ok, msg):
    if not ok: raise ValueError(msg)

def read_csv(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def parse_run(path,threads):
    text=path.read_text()
    for pat in [r'STREAM version \$Revision: 5\.10 \$',r'Array size = 40000000 \(elements\)',r'This system uses 8 bytes per array element',r'Each kernel will be executed 20 times',r'Solution Validates: avg error less than 1\.000000e-13 on all three arrays',rf'^Number of Threads requested\s*=\s*{threads}\s*$',rf'^Number of Threads counted\s*=\s*{threads}\s*$']:
        require(re.search(pat,text,re.M),f'{path}: missing {pat}')
    out={}
    for k, b in KERNELS.items():
        matches=re.findall(rf'^{k}:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$',text,re.M)
        require(len(matches)==1,f'{path}: {k} count')
        rate,avg,lo,hi=map(float,matches[0])
        require(0<lo<=avg<=hi and rate>0,f'{path}: invalid timing')
        require(abs(rate-b*40000000/1e6/lo)/rate<0.001,f'{path}: inconsistent rate')
        out[k]=(rate,avg,lo,hi)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path('.'))
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); raw=a.raw.resolve(); out=a.out.resolve(); repo=a.repo.resolve()
    require(not out.exists() or not any(out.iterdir()),'Output directory must be empty or absent; preserve previous evidence')
    manifest={}
    for line in (raw/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1); path=(raw/name).resolve()
        require(path.is_relative_to(raw) and path.is_file(),f'Invalid manifest path {name}')
        require(path not in manifest and sha(path)==digest,f'Checksum mismatch or duplicate {name}')
        manifest[path]=digest
    require(len(manifest)==44,'Expected 44 evidence entries')
    require(set(manifest)=={f.resolve() for f in raw.rglob('*') if f.is_file() and f.name!='SHA256SUMS'},'Unexpected or missing evidence files')
    pilot=parse_run(raw/'pilot/Vito_threads1.txt',1)
    rows=[]; summary=[]; scaling=[]; pred=[]; comparison=[]; network=[]; contention=[]
    source_sha=sha(raw/'stream.c')
    for node, ts in NODES.items():
        env=(raw/node/'environment.txt').read_text()
        require(source_sha in env and '-O3 -march=native -fopenmp' in env and 'STREAM_ARRAY_SIZE=40000000' in env and 'NTIMES=20' in env,f'{node}: environment mismatch')
        expected={f'{node}_threads{t}_rep{r}.txt' for t in ts for r in (1,2,3)}
        require(expected=={f.name for f in (raw/node/'raw').glob('*.txt')},f'{node}: file matrix mismatch')
        for t in ts:
            for r in (1,2,3):
                path=raw/node/'raw'/f'{node}_threads{t}_rep{r}.txt'
                for k,(rate,avg,lo,hi) in parse_run(path,t).items():
                    rows.append(dict(node=node,threads=t,repetition=r,kernel=k,best_MBps=rate,best_GBps=rate/1000,avg_seconds=avg,min_seconds=lo,max_seconds=hi,source_file=str(path.relative_to(raw))))
        for t in ts:
            for k in KERNELS:
                rates=[x['best_GBps'] for x in rows if (x['node'],x['threads'],x['kernel'])==(node,t,k)]
                m=median(rates); lo=min(rates); hi=max(rates)
                summary.append(dict(node=node,threads=t,kernel=k,repetitions=len(rates),median_GBps=m,min_GBps=lo,max_GBps=hi,spread_GBps=hi-lo,spread_percent=100*(hi-lo)/m))
    require(len(rows)==132 and len(summary)==44,'Wrong measurement counts')
    lookup={(x['node'],x['threads'],x['kernel']):x['median_GBps'] for x in summary}
    for node,ts in NODES.items():
        for t in ts:
            for k in KERNELS:
                rate=lookup[node,t,k]; gain=rate/lookup[node,1,k]
                scaling.append(dict(node=node,threads=t,kernel=k,median_GBps=rate,speedup_vs_one_thread=gain,efficiency_percent=100*gain/t))
            for n in GRIDS:
                b=lookup[node,t,'Copy']; sec=16*(n-1)**2/(b*1e9)
                pred.append(dict(node=node,threads=t,N=n,copy_GBps=b,nominal_bytes_per_update=16,nominal_bytes_per_step=16*(n-1)**2,estimated_step_seconds=sec,estimated_step_ms=1000*sec,estimated_500step_seconds=500*sec,estimated_MLUPS=b*1000/16))
    base=repo/'results/analysis'
    input_paths=[base/'baseline/serial_summary.csv',base/'cloud_serial/serial_summary.csv',base/'baseline/strong_summary.csv',base/'cloud_strong_scaling/cloud_strong_summary.csv',base/'cloud_contention/contention_summary.csv',base/'cloud_network/architecture_comparison.csv']
    serial={key:read_csv(path) for key,path in zip(('original','cloud'),input_paths[:2])}
    for node,ts in NODES.items():
        for arch in (('original',) if node=='Vito' else ('cloud',) if node=='heat-master' else ('original','cloud')):
            for n in GRIDS:
                x=next(x for x in serial[arch] if x['machine']==MACHINES[node] and int(x['N'])==n)
                b=lookup[node,1,'Copy']; est=16*(n-1)**2/(b*1e9); observed=float(x['median_seconds'])/int(x['steps'])
                comparison.append(dict(architecture=arch,node=node,N=n,steps=int(x['steps']),copy_1thread_GBps=b,estimated_step_ms=est*1000,measured_serial_step_ms=observed*1000,measured_over_estimate=observed/est,nominal_solver_GBps=16*(n-1)**2/observed/1e9,source_csv=str(input_paths[0 if arch=='original' else 1].relative_to(repo))))
    for arch,path in zip(('original','cloud'),input_paths[2:4]):
        data=read_csv(path)
        for n in GRIDS:
            for scope in ('local','distributed'):
                candidates=[x for x in data if int(x['N'])==n and (x['distributed'].lower()=='true')==(scope=='distributed')]
                x=min(candidates,key=lambda x:float(x['median_seconds']))
                k=500 if 'steps' not in x else int(x['steps'])
                network.append(dict(architecture=arch,N=n,scope=scope,P=int(x['P']),placement=x['placement'],decomp=x['decomp'],measured_step_ms=float(x['median_seconds'])*1000/k,measured_comp_step_ms=float(x['median_run_comp'])*1000/k,measured_comm_step_ms=float(x['median_run_comm'])*1000/k,measured_comm_percent=float(x['median_run_comm_percent']),predicted_step_ms=float(x['predicted_total'])*1000/k,predicted_comp_step_ms=float(x['predicted_comp'])*1000/k,predicted_comm_step_ms=float(x['predicted_comm'])*1000/k,predicted_comm_percent=100*float(x['predicted_comm'])/float(x['predicted_total']),measured_speedup=float(x['speedup']),predicted_speedup=float(x['serial_seconds'])/float(x['predicted_total']),source_csv=str(path.relative_to(repo))))
    for x in read_csv(input_paths[4]):
        node={'master':'heat-master','worker1':'heat-worker-1','worker2':'heat-worker-2'}[x['host']]; t=int(x['concurrency'])
        if t not in NODES[node]: continue
        contention.append(dict(node=node,N=x['N'],concurrent_serial_jobs=t,measured_contention_factor=x['contention_factor'],measured_solver_throughput_gain=x['throughput_gain'],stream_copy_gain=lookup[node,t,'Copy']/lookup[node,1,'Copy'],stream_triad_gain=lookup[node,t,'Triad']/lookup[node,1,'Triad']))
    out.mkdir(parents=True,exist_ok=True); plots=out/'plots'; plots.mkdir()
    for name,table in [('raw_measurements',rows),('bandwidth_summary',summary),('thread_scaling',scaling),('memory_step_predictions',pred),('stencil_comparison',comparison),('baseline_bottleneck_comparison',network),('contention_comparison',contention)]: write_csv(out/(name+'.csv'),table)
    (out/'input_SHA256SUMS.txt').write_text('\n'.join([f'{sha(raw/"SHA256SUMS")}  raw/SHA256SUMS']+[f'{sha(f)}  {f.relative_to(repo)}' for f in input_paths])+'\n')
    # Plot aggregate rates with observed range across three runs.
    labels=list(NODES); xx=list(range(4)); fig,ax=plt.subplots(figsize=(8.4,4.6),layout='constrained')
    for offset,k in [(-.18,'Copy'),(.18,'Triad')]:
        data=[next(x for x in summary if (x['node'],x['threads'],x['kernel'])==(node,max(NODES[node]),k)) for node in labels]
        y=[x['median_GBps'] for x in data]; err=[[x['median_GBps']-x['min_GBps'] for x in data],[x['max_GBps']-x['median_GBps'] for x in data]]
        ax.bar([i+offset for i in xx],y,.34,yerr=err,capsize=3,label=k)
    ax.set_xticks(xx,[f'{node}\n{max(NODES[node])} threads' for node in labels]); ax.set_ylabel('Bandwidth (GB/s)'); ax.set_title('Memory bandwidth at configured slot counts'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.savefig(plots/'bandwidth_by_node.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.4,4.6),layout='constrained')
    for node,ts in NODES.items(): ax.plot(ts,[lookup[node,t,'Triad'] for t in ts],marker='o',label=node)
    ax.set_xticks([1,2,4]); ax.set_xlabel('OpenMP threads'); ax.set_ylabel('Triad median (GB/s)'); ax.set_title('Memory bandwidth scaling'); ax.legend(); ax.grid(alpha=.2); fig.savefig(plots/'bandwidth_thread_scaling.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained'); data=[x for x in comparison if x['N']==8192 and (x['architecture']=='cloud' or x['node']=='Vito')]; ix=list(range(len(data)))
    for offset,key,label in [(-.18,'estimated_step_ms','16 B/update Copy proxy'),(.18,'measured_serial_step_ms','Historical serial median')]: ax.bar([i+offset for i in ix],[x[key] for x in data],.34,label=label)
    ax.set_xticks(ix,[x['node'] for x in data]); ax.set_ylabel('Time per step (ms)'); ax.set_title('N=8192: memory estimate vs. serial solver'); ax.legend(); ax.grid(axis='y',alpha=.2); fig.savefig(plots/'memory_vs_measured.png',dpi=180); plt.close(fig)
    print('44 evidence checksums verified; 33 formal runs and 1 pilot validated; 132 measurements; 44 kernel summaries.')
    print('MEMORY BANDWIDTH ANALYSIS: PASS')

if __name__=='__main__': main()
