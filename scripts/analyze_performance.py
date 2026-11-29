#!/usr/bin/env python3
"""Offline baseline analysis; never invokes MPI or modifies raw data."""
import argparse
import itertools
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
args = parser.parse_args()
root = args.root.resolve()
raw = root / 'results/raw'
out = root / 'results/analysis/baseline'
plots = root / 'plots/performance_baseline'
out.mkdir(parents=True, exist_ok=True)
plots.mkdir(parents=True, exist_ok=True)
keys = ['N','P','placement','decomp']
series = list(itertools.product(['node','slot'],['strips','blocks']))
Ns = [512,2048,8192]
serial_dirs = {m: raw / d for m,d in {'master':'serial_master_20261128T231710718077Z','worker1':'serial_worker1_20261128T232445250326Z','worker2':'serial_worker2_20261128T232951776549Z'}.items()}
net_dir = raw / 'network_20261128T234216445258Z'

def read_scaling(kind):
    directory = raw / f'{kind}_scaling_500steps'
    df = pd.read_csv(directory/'measurements.csv')
    expected = {(n,p,pl,d,r) for p in range(1,11) for n in (Ns if kind=='strong' else [1+round(1024*math.sqrt(p))]) for pl,d in series for r in range(1,4)}
    actual = list(df[keys+['repetition']].itertuples(index=False,name=None))
    assert set(actual)==expected and len(actual)==len(expected), kind
    assert (df['case'].astype(str)=='2').all() and (df.steps==500).all() and np.allclose(df.r,.24,rtol=0,atol=1e-12)
    assert np.isfinite(df[['t_total','t_comp_slowest','t_comm_slowest','communication_percent']]).all().all()
    assert (df.t_total>0).all() and (df[['t_comp_slowest','t_comm_slowest']]>=0).all().all()
    assert ((df.t_comp_slowest+df.t_comm_slowest)<=df.t_total+np.maximum(1e-9,df.t_total*1e-9)).all()
    assert np.allclose(df.communication_percent,100*df.t_comm_slowest/df.t_total)
    assert (df.px*df.py==df.P).all()
    assert all(len(m.split(';'))==p for m,p in zip(df.rank_mapping,df.P))
    assert all((directory/f'N{n}_P{p:02d}_{pl}_{d}_rep{r}.txt').is_file() for n,p,pl,d,r in actual)
    if kind=='weak':
        work=(df.N-1)**2/df.P
        assert np.allclose(work,df.mean_nodes_per_rank) and (abs(work/1024**2-1)<.001).all()
    return df

sraw,wraw=read_scaling('strong'),read_scaling('weak')
serial_raw=pd.concat([pd.read_csv(d/'measurements.csv') for d in serial_dirs.values()],ignore_index=True)
serial=pd.concat([pd.read_csv(d/'summary.csv') for d in serial_dirs.values()],ignore_index=True)
assert len(serial_raw)==45 and len(serial)==15
assert set(serial_raw[['machine','N','repetition']].itertuples(index=False,name=None))==set(itertools.product(serial_dirs,[512,1024,2048,4096,8192],range(1,4)))
for row in serial.itertuples():
    sample=serial_raw[(serial_raw.machine==row.machine)&(serial_raw.N==row.N)].t_total
    assert np.allclose([sample.min(),sample.median(),sample.max()],[row.min_seconds,row.median_seconds,row.max_seconds])
net=pd.read_csv(net_dir/'network_model.csv')
assert len(net)==6
net_sweeps=list(net_dir.glob('*_rep[123].csv'))
assert len(net_sweeps)==18
for file in net_sweeps:
    a=pd.read_csv(file)
    assert list(a.bytes)==[2**i for i in range(3,25)] and np.isfinite(a.oneway_seconds).all() and (a.oneway_seconds>0).all()
pred=pd.read_csv(root/'results/predictions/strong_scaling_predictions.csv')
assert len(pred)==120 and not pred.duplicated(keys).any()

def aggregate(df):
    a=df.groupby(keys,as_index=False).agg(repetitions=('t_total','size'),median_seconds=('t_total','median'),min_seconds=('t_total','min'),max_seconds=('t_total','max'),median_comm_percent=('communication_percent','median'))
    # A representative actual median-runtime repetition provides additive components.
    # Do not add independent medians or rank-wise maxima.
    mid=df.merge(a[keys+['median_seconds']],on=keys)
    mid=mid[mid.t_total==mid.median_seconds].sort_values('repetition').drop_duplicates(keys)
    columns=keys+['repetition','t_comp_slowest','t_comm_slowest','communication_percent','px','py','rank_mapping','slowest_machine']
    if 'mean_nodes_per_rank' in df: columns+=['mean_nodes_per_rank','min_nodes_per_rank','max_nodes_per_rank']
    a=a.merge(mid[columns],on=keys,validate='one_to_one').rename(columns={'repetition':'median_run_repetition','t_comp_slowest':'median_run_comp','t_comm_slowest':'median_run_comm','communication_percent':'median_run_comm_percent'})
    a['median_run_other']=a.median_seconds-a.median_run_comp-a.median_run_comm
    a['spread_percent']=100*(a.max_seconds-a.min_seconds)/a.median_seconds
    a['distributed']=a.rank_mapping.str.split(';').map(lambda x:len(set(x))>1)
    return a
s,w=aggregate(sraw),aggregate(wraw)
base=serial[serial.machine=='master'].set_index('N').median_seconds
s['serial_seconds']=s.N.map(base)
s['speedup']=s.serial_seconds/s.median_seconds
s['efficiency']=s.speedup/s.P
s['speedup_min']=s.serial_seconds/s.max_seconds
s['speedup_max']=s.serial_seconds/s.min_seconds
s['efficiency_min']=s.speedup_min/s.P
s['efficiency_max']=s.speedup_max/s.P
for a,group in [(s,['N','placement','decomp']),(w,['placement','decomp'])]:
    a['mpi_p1_seconds']=a.merge(a[a.P==1][group+['median_seconds']].rename(columns={'median_seconds':'p1'}),on=group,how='left')['p1'].to_numpy()
    a['relative_to_p1']=a.mpi_p1_seconds/a.median_seconds
    a['relative_to_p1_min']=a.mpi_p1_seconds/a.max_seconds
    a['relative_to_p1_max']=a.mpi_p1_seconds/a.min_seconds
s=s.merge(pred,on=keys+['px','py'],validate='one_to_one')
assert len(s)==120
s['signed_model_error_percent']=100*(s.predicted_total/s.median_seconds-1)
s['absolute_model_error_percent']=s.signed_model_error_percent.abs()
# Reproduce the original model offline and change ONLY startup latency for the hypothetical scenario.
coeff={(r.machine,r.N):r.median_seconds_per_update for r in serial.itertuples()}
network={tuple(sorted(r.pair.split('_'))):(r.latency_seconds,r.seconds_per_byte) for r in net.itertuples()}
def model(row, latency=None):
    n,p,px,py=row.N,row.P,row.px,row.py
    mapping=row.rank_mapping.split(';')
    def size(parts,coord):
        q,r=divmod(n-1,parts);return q+(coord<r)
    totals=[]
    for rank,machine in enumerate(mapping):
        x,y=rank%px,rank//px
        nx,ny=size(px,x),size(py,y)
        def cost(neighbor,bytes_):
            if neighbor is None:return 0.
            ts,tw=network[tuple(sorted((machine,mapping[neighbor])))]
            if latency is not None:ts=latency
            return ts+bytes_*tw
        rb=8*(n+1 if row.decomp=='strips' else nx)
        cb=8*ny
        comm=2*max(cost(rank-px if y>0 else None,rb),cost(rank+px if y+1<py else None,rb))
        if row.decomp=='blocks':comm+=2*max(cost(rank-1 if x>0 else None,cb),cost(rank+1 if x+1<px else None,cb))
        totals.append(500*(coeff[machine,n]*nx*ny+comm))
    return max(totals)
assert np.allclose([model(r) for r in s.itertuples()],s.predicted_total,rtol=1e-12,atol=1e-12)
s['hypothetical_1us_seconds']=[model(r,1e-6) for r in s.itertuples()]
s['hypothetical_1us_speedup']=s.serial_seconds/s.hypothetical_1us_seconds
s.to_csv(out/'strong_summary.csv',index=False)
w.to_csv(out/'weak_summary.csv',index=False)
serial.to_csv(out/'serial_summary.csv',index=False)
net.to_csv(out/'network_model.csv',index=False)
comp=s[s.P.isin([4,8])].pivot(index=['N','P','placement'],columns='decomp',values=['median_seconds','predicted_total','min_seconds','max_seconds'])
comp.columns=['_'.join(x) for x in comp.columns]
comp=comp.reset_index()
comp['measured_winner']=np.where(comp.median_seconds_blocks<comp.median_seconds_strips,'blocks','strips')
comp['predicted_winner']=np.where(comp.predicted_total_blocks<comp.predicted_total_strips,'blocks','strips')
comp['winner_agrees']=comp.measured_winner==comp.predicted_winner
comp.to_csv(out/'strip_block_comparison.csv',index=False)
s.groupby(['N','distributed']).absolute_model_error_percent.agg(['count','mean','median','max']).to_csv(out/'model_error_summary.csv')
best=s.loc[s.groupby(['N','distributed']).median_seconds.idxmin()];best.to_csv(out/'best_configurations.csv',index=False)
s[s.distributed].sort_values(['N','median_seconds']).to_csv(out/'distributed_crossover.csv',index=False)

# All figures retain the baseline and min/max spread where appropriate.
def finish(name):
    plt.tight_layout();plt.savefig(plots/f'{name}.png',dpi=180,bbox_inches='tight');plt.close()
def line(a,col,label,low=None,high=None,**kw):
    a=a.sort_values('P');x=a.P.to_numpy();y=a[col].to_numpy()
    if low and high:
        plt.errorbar(x,y,yerr=[np.maximum(0,y-a[low].to_numpy()),np.maximum(0,a[high].to_numpy()-y)],marker='o',capsize=2,label=label,**kw)
    else:plt.plot(x,y,marker='o',label=label,**kw)
def setup(title,y,log=False):
    plt.figure(figsize=(8,5));plt.title(title);plt.ylabel(y);plt.xlabel('MPI processes');plt.xticks(range(1,11));plt.grid(alpha=.25)
    if log:plt.yscale('log')
def end(name):plt.legend(fontsize=8);finish(name)
for col,scale,y,name in [('median_seconds',1,'Runtime (s)','serial_runtime'),('median_seconds_per_grid_node',1e9,'Time per grid node per step (ns)','serial_node_cost')]:
    plt.figure(figsize=(8,5))
    for m,a in serial.groupby('machine'):
        a=a.sort_values('N');v=a[col]*scale
        if col=='median_seconds':plt.errorbar(a.N,v,yerr=[v-a.min_seconds,a.max_seconds-v],marker='o',capsize=3,label=m)
        else:
            q=serial_raw[serial_raw.machine==m].groupby('N').seconds_per_grid_node.agg(['min','max']).reindex(a.N)
            plt.errorbar(a.N,v,yerr=[v.to_numpy()-q['min'].to_numpy()*scale,q['max'].to_numpy()*scale-v.to_numpy()],marker='o',capsize=3,label=m)
    plt.xscale('log',base=2);plt.yscale('log');plt.xticks([512,1024,2048,4096,8192],[512,1024,2048,4096,8192]);plt.xlabel('N (intervals)');plt.ylabel(y);plt.grid(alpha=.25);end(name)
for n in Ns:
    a=s[s.N==n]
    for col,y,name,log,low,high in [('median_seconds','Runtime (s)','runtime',True,'min_seconds','max_seconds'),('speedup','Speedup vs master serial','speedup',True,'speedup_min','speedup_max'),('efficiency','Efficiency (fraction)','efficiency',True,'efficiency_min','efficiency_max'),('median_comm_percent','Communication share (%)','communication',False,None,None),('absolute_model_error_percent','Absolute relative error (%)','model_error',False,None,None),('hypothetical_1us_seconds','Predicted runtime (s)','hypothetical_1us',True,None,None)]:
        setup(f'Strong scaling — N={n}: {y}',y,log)
        for pl,d in series:line(a[(a.placement==pl)&(a.decomp==d)],col,f'{pl} / {d}',low,high)
        if name in ['runtime','hypothetical_1us']:plt.axhline(base[n],ls='--',label='Master serial')
        if name in ['speedup','efficiency']:plt.axhline(1,ls='--',label='Reference = 1')
        end(f'strong_{n}_{name}')
    setup(f'Original model vs measurements — N={n}','Runtime (s)',True)
    for pl,d in series:
        b=a[(a.placement==pl)&(a.decomp==d)].sort_values('P')
        l,=plt.plot(b.P,b.median_seconds,marker='o',label=f'{pl}/{d} measured')
        plt.fill_between(b.P.to_numpy(),b.min_seconds.to_numpy(),b.max_seconds.to_numpy(),color=l.get_color(),alpha=.12)
        plt.plot(b.P,b.predicted_total,ls='--',color=l.get_color(),label=f'{pl}/{d} model')
    end(f'strong_{n}_model_overlay')
    b=a[a.P.isin([4,8])].copy(); labels=[f'{r.P} {r.placement}\n{r.decomp}' for r in b.itertuples()]
    plt.figure(figsize=(10,5));x=np.arange(len(b));bottom=np.zeros(len(b))
    for col,label in [('median_run_comp','Computation'),('median_run_comm','Halo + waiting'),('median_run_other','Other loop overhead')]:
        v=b[col].clip(lower=0).to_numpy();plt.bar(x,v,bottom=bottom,label=label);bottom+=v
    plt.xticks(x,labels,rotation=20,ha='right');plt.ylabel('Seconds');plt.title(f'Median-runtime repetition breakdown — N={n}');end(f'strong_{n}_breakdown')
    for factor,level,other in [('placement',['node','slot'],'decomp'),('decomp',['strips','blocks'],'placement')]:
        setup(f'N={n}: {level[0]} / {level[1]} runtime ratio','Runtime ratio',True)
        for v in a[other].unique():
            b=a[a[other]==v].pivot(index='P',columns=factor,values='median_seconds').reset_index();b['ratio']=b[level[0]]/b[level[1]];line(b,'ratio',v)
        plt.axhline(1,ls='--',label='Equal runtime');end(f'strong_{n}_{factor}_ratio')
for col,y,name,log,low,high in [('median_seconds','Runtime (s)','runtime',True,'min_seconds','max_seconds'),('relative_to_p1','Weak efficiency (fraction)','efficiency',True,'relative_to_p1_min','relative_to_p1_max'),('median_comm_percent','Communication share (%)','communication',False,None,None),('mean_nodes_per_rank','Mean interior nodes/rank','workload',False,None,None)]:
    setup(f'Weak scaling: {y}',y,log)
    for pl,d in series:line(w[(w.placement==pl)&(w.decomp==d)],col,f'{pl} / {d}',low,high)
    if name=='efficiency':plt.axhline(1,ls='--',label='Ideal')
    if name=='workload':plt.axhline(1024**2,ls='--',label='Target')
    end('weak_'+name)
plt.figure(figsize=(8,5))
for distributed,a in best.groupby('distributed'):
    a=a.sort_values('N');plt.plot(a.N,a.speedup,marker='o',label='Best distributed' if distributed else 'Best local')
plt.axhline(1,ls='--',label='Serial reference');plt.xscale('log',base=2);plt.yscale('log');plt.xticks(Ns,Ns);plt.xlabel('N (intervals)');plt.ylabel('Best measured median speedup');plt.grid(alpha=.25);end('crossover')
print(f'PASS: 45 serial, {len(net_sweeps)*22} network, {len(sraw)} strong, {len(wraw)} weak measurements; original model reproduced for {len(s)} configurations')
print(f'Strip/block winner agreement: {comp.winner_agrees.sum()}/{len(comp)}')
print(f'Wrote {len(list(plots.glob("*.png")))} plots and {len(list(out.glob("*.csv")))} CSV tables')
