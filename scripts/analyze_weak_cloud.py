#!/usr/bin/env python3
"""Offline matched weak scaling analysis; never launches MPI or edits inputs."""
import argparse
import hashlib
import itertools
import math
from pathlib import Path
import tempfile
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PS = [1, 4, 8, 10]
KEY = ['N', 'P', 'placement', 'decomp']
SERIES = list(itertools.product(['node', 'slot'], ['strips', 'blocks']))
ARCH = ['original', 'cloud']

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def close(a, b):
    return np.allclose(a, b, rtol=1e-9, atol=1e-10)

def read(root, arch):
    directory = root/'results/raw'/('weak_scaling_500steps' if arch == 'original' else 'cloud_weak_scaling_500steps')
    file = directory/'measurements.csv'
    df = pd.read_csv(file)
    expected = {(1+round(1024*math.sqrt(p)),p,m,d,r) for p in (range(1,11) if arch=='original' else PS) for m,d in SERIES for r in (1,2,3)}
    actual = list(df[KEY+['repetition']].itertuples(index=False,name=None))
    require(len(actual)==len(expected) and set(actual)==expected, f'{arch}: coverage')
    require((df['case']==2).all() and (df.steps==500).all() and close(df.r,.24),f'{arch}: controls')
    timing=['t_total','t_comp','t_comm','t_comp_slowest','t_comm_slowest','communication_percent']
    require(np.isfinite(df[timing]).all().all() and (df[timing]>=0).all().all() and (df.t_total>0).all(),f'{arch}: timing')
    require((df.t_comp_slowest+df.t_comm_slowest<=df.t_total+np.maximum(1e-9,df.t_total*1e-9)).all(), f'{arch}: timing sum')
    require(close(df.communication_percent,100*df.t_comm_slowest/df.t_total),f'{arch}: communication share')
    require(((df.px>0)&(df.py>0)&(df.px*df.py==df.P)).all(),f'{arch}: topology')
    work=(df.N-1)**2/df.P
    require((df.target_nodes_per_rank==1024**2).all() and close(work,df.mean_nodes_per_rank) and (abs(work/1024**2-1)<.001).all(), f'{arch}: mean workload')
    for r in df.itertuples():
        m=r.rank_mapping.split(';')
        require(len(m)==r.P and set(m)<={'master','worker1','worker2'},f'{arch}: mapping')
        require(0<=r.slowest_rank<r.P and m[r.slowest_rank]==r.slowest_machine,f'{arch}: slowest rank')
        require(r.decomp!='strips' or r.px==1,f'{arch}: strips topology')
        require(r.min_nodes_per_rank==((r.N-1)//r.px)*((r.N-1)//r.py) and r.max_nodes_per_rank==math.ceil((r.N-1)/r.px)*math.ceil((r.N-1)/r.py),f'{arch}: partition sizes')
        log=directory/f'N{r.N}_P{r.P:02d}_{r.placement}_{r.decomp}_rep{r.repetition}.txt'
        require(log.is_file() and log.stat().st_size>0,f'{arch}: missing/empty {log}')
    records=[]
    for k,g in df.groupby(KEY,sort=True):
        require(len(g)==3 and all(g[c].nunique()==1 for c in ['px','py','rank_mapping','mean_nodes_per_rank','min_nodes_per_rank','max_nodes_per_rank']),f'{arch}: group mismatch {k}')
        t=g.t_total.median()
        r=g[g.t_total==t].sort_values('repetition').iloc[0]
        m=r.rank_mapping.split(';')
        edges=[]
        for q in range(r.P):
            x,y=q%r.px,q//r.px
            if y+1<r.py: edges.append((q,q+r.px))
            if r.decomp=='blocks' and x+1<r.px: edges.append((q,q+1))
        d=dict(zip(KEY,k))
        d.update(repetitions=3,median_seconds=t,min_seconds=g.t_total.min(),max_seconds=g.t_total.max(),median_comm_percent=g.communication_percent.median(),median_run_repetition=r.repetition,median_run_comp=r.t_comp_slowest,median_run_comm=r.t_comm_slowest,median_run_comm_percent=r.communication_percent,px=r.px,py=r.py,rank_mapping=r.rank_mapping,slowest_machine=r.slowest_machine,mean_nodes_per_rank=r.mean_nodes_per_rank,min_nodes_per_rank=r.min_nodes_per_rank,max_nodes_per_rank=r.max_nodes_per_rank,median_run_other=t-r.t_comp_slowest-r.t_comm_slowest,spread_percent=100*(g.t_total.max()-g.t_total.min())/t,distributed=len(set(m))>1,halo_interfaces=len(edges),cross_machine_interfaces=sum(m[a]!=m[b] for a,b in edges),master_ranks=m.count('master'),worker1_ranks=m.count('worker1'),worker2_ranks=m.count('worker2'))
        records.append(d)
    a=pd.DataFrame(records)
    a=a.merge(a[a.P==1][['placement','decomp','median_seconds']].rename(columns={'median_seconds':'mpi_p1_seconds'}),on=['placement','decomp'],validate='many_to_one')
    a['relative_to_p1']=a.mpi_p1_seconds/a.median_seconds
    a['relative_to_p1_min']=a.mpi_p1_seconds/a.max_seconds
    a['relative_to_p1_max']=a.mpi_p1_seconds/a.min_seconds
    a['weak_efficiency_pct']=100*a.relative_to_p1
    a['weak_efficiency_min_pct']=100*a.relative_to_p1_min
    a['weak_efficiency_max_pct']=100*a.relative_to_p1_max
    a['work_imbalance_pct']=100*(a.max_nodes_per_rank/a.mean_nodes_per_rank-1)
    a['work_target_deviation_pct']=100*(a.mean_nodes_per_rank/1024**2-1)
    print(f'{arch}: {len(df)} raw runs, {len(a)} groups validated')
    return a,file

def compare_history(a,file):
    h=pd.read_csv(file)
    require(len(h)==40 and not h.duplicated(KEY).any(),'historical summary coverage')
    merged=a.merge(h,on=KEY,validate='one_to_one',suffixes=('_new','_old'))
    require(len(merged)==40,'historical summary keys')
    for c in h.columns:
        if c in KEY: continue
        x,y=merged[c+'_new'],merged[c+'_old']
        require(close(x,y) if pd.api.types.is_numeric_dtype(y) else x.equals(y),f'historical summary mismatch: {c}')
    print('Historical summary agreement: 40/40 groups, all historical columns')

def ratios(a,kind):
    pivot='placement' if kind=='placement' else 'decomp'
    index=['architecture','N','P','decomp' if kind=='placement' else 'placement']
    p=a.pivot(index=index,columns=pivot,values='median_seconds').reset_index()
    p['ratio_node_over_slot' if kind=='placement' else 'ratio_strips_over_blocks']=p.node/p.slot if kind=='placement' else p.strips/p.blocks
    return p

def plots(a,matched,out):
    folder=out/'plots';folder.mkdir()
    colors=['C0','C1','C2','C3']
    def finish(fig,ax,name,y,log=False):
        ax.set_xlabel('MPI processes P');ax.set_ylabel(y);ax.set_xticks(PS);ax.grid(alpha=.25)
        if log: ax.set_yscale('log')
        ax.legend(fontsize=7);fig.tight_layout();fig.savefig(folder/f'{name}.png',dpi=160);plt.close(fig)
    for name,col,y,lo,hi,log in [
        ('runtime','median_seconds','Runtime (s)','min_seconds','max_seconds',True),
        ('weak_efficiency','weak_efficiency_pct','Weak scaling efficiency (%)','weak_efficiency_min_pct','weak_efficiency_max_pct',False),
        ('communication','median_comm_percent','Median communication share (%)',None,None,False),
        ('variability','spread_percent','Observed spread (%)',None,None,False),
        ('workload_imbalance','work_imbalance_pct','Max rank work above mean (%)',None,None,False)]:
        fig,ax=plt.subplots(figsize=(9,5))
        for arch in ARCH:
            for i,(m,d) in enumerate(SERIES):
                g=a[(a.architecture==arch)&(a.placement==m)&(a.decomp==d)].sort_values('P')
                ax.plot(g.P,g[col],marker='o',color=colors[i],linestyle='-' if arch=='cloud' else '--',label=f'{arch} {m} {d}')
                if lo: ax.fill_between(g.P.to_numpy(),g[lo].to_numpy(),g[hi].to_numpy(),color=colors[i],alpha=.07)
        if name=='weak_efficiency': ax.axhline(100,color='gray',linestyle=':',label='ideal')
        ax.set_title('Matched weak scaling: '+name.replace('_',' '));finish(fig,ax,name,y,log)
    fig,ax=plt.subplots(figsize=(9,5))
    for i,(m,d) in enumerate(SERIES):
        g=matched[(matched.placement==m)&(matched.decomp==d)].sort_values('P')
        ax.plot(g.P,g.architecture_gain,marker='o',color=colors[i],label=f'{m} {d}')
    ax.axhline(1,color='gray',linestyle=':',label='equal runtime');ax.set_title('Original / cloud runtime');finish(fig,ax,'architecture_gain','Architecture gain (ratio)',True)
    for arch in ARCH:
        fig,ax=plt.subplots(figsize=(10,5))
        g=a[a.architecture==arch].sort_values(['P','placement','decomp']);x=np.arange(len(g));c=g.median_run_comp.to_numpy();m=g.median_run_comm.to_numpy();o=np.maximum(0,g.median_run_other.to_numpy())
        ax.bar(x,c,label='Computation');ax.bar(x,m,bottom=c,label='MPI communication / waiting');ax.bar(x,o,bottom=c+m,label='Other (nonnegative for plotting)')
        ax.set_xticks(x);ax.set_xticklabels([f'{r.P} {r.placement} {r.decomp}' for r in g.itertuples()],rotation=65,ha='right',fontsize=8);ax.set_ylabel('Seconds');ax.set_title(f'{arch}: median-runtime repetition, slowest rank');ax.legend();fig.tight_layout();fig.savefig(folder/f'{arch}_breakdown.png',dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);args=parser.parse_args();root=args.root.resolve()
    out=root/'results/analysis/cloud_weak_scaling';require(not out.exists(),f'Output already exists: {out}')
    original,of=read(root,'original');cloud,cf=read(root,'cloud')
    historical=root/'results/analysis/baseline/weak_summary.csv';compare_history(original,historical)
    original=original[original.P.isin(PS)].copy();require(len(original)==len(cloud)==16,'matched groups')
    matched=original.merge(cloud,on=KEY,validate='one_to_one',suffixes=('_original','_cloud'));require(len(matched)==16,'matching')
    for c in ['px','py','rank_mapping','mean_nodes_per_rank','min_nodes_per_rank','max_nodes_per_rank']:
        require((matched[c+'_original']==matched[c+'_cloud']).all(),f'matched {c}')
    matched['architecture_gain']=matched.median_seconds_original/matched.median_seconds_cloud
    matched['runtime_reduction_pct']=100*(1-1/matched.architecture_gain)
    matched['weak_efficiency_difference_pp']=matched.weak_efficiency_pct_cloud-matched.weak_efficiency_pct_original
    gains=matched.groupby('P',as_index=False).architecture_gain.agg(count='size',median='median',min='min',max='max',cloud_faster=lambda x:(x>1).sum(),original_faster=lambda x:(x<1).sum(),ties=lambda x:(x==1).sum())
    a=pd.concat([original.assign(architecture='original'),cloud.assign(architecture='cloud')],ignore_index=True)
    best=a.loc[a.groupby(['architecture','P']).median_seconds.idxmin()].copy()
    variability=a[ ['architecture']+KEY+['spread_percent','min_seconds','median_seconds','max_seconds'] ].sort_values('spread_percent',ascending=False)
    work=a[['architecture']+KEY+['mean_nodes_per_rank','min_nodes_per_rank','max_nodes_per_rank','work_imbalance_pct','work_target_deviation_pct','cross_machine_interfaces']]
    tables={'cloud_weak_summary':cloud,'original_matched_summary':original,'matched_architecture_comparison':matched,'architecture_gain_summary':gains,'best_configurations':best,'placement_comparison':ratios(a,'placement'),'decomposition_comparison':ratios(a,'decomposition'),'variability_summary':variability,'workload_summary':work}
    report='\n'.join(['MATCHED WEAK SCALING: 16 groups, 48 runs per architecture','Fixed 500 steps; approximate fixed interior nodes per rank, not fixed physical time.','Weak efficiency = matching MPI P=1 median / P median; ranges use observed min/max with fixed P=1 median.','Gain = original / cloud median runtime. Communication includes waiting.','\nARCHITECTURE GAINS',gains.to_string(index=False,float_format=lambda v:f'{v:.4f}'),'\nMATCHED CONFIGURATIONS',matched[KEY+['median_seconds_original','median_seconds_cloud','architecture_gain','weak_efficiency_pct_original','weak_efficiency_pct_cloud']].to_string(index=False,float_format=lambda v:f'{v:.4f}'),'\nBEST RUNTIMES',best[['architecture']+KEY+['median_seconds','weak_efficiency_pct']].to_string(index=False,float_format=lambda v:f'{v:.4f}'),'\nP=10 TIMING DETAILS',a[a.P==10][['architecture','placement','decomp','median_seconds','median_run_comp','median_run_comm','median_run_comm_percent','spread_percent','cross_machine_interfaces']].to_string(index=False,float_format=lambda v:f'{v:.4f}'),'\nHIGHEST VARIABILITY',variability.head(8).to_string(index=False,float_format=lambda v:f'{v:.4f}')])+'\n'
    tmp=Path(tempfile.mkdtemp(prefix='.weak-analysis-',dir=out.parent))
    try:
        for name,table in tables.items(): table.to_csv(tmp/f'{name}.csv',index=False)
        (tmp/'analysis_report.txt').write_text(report)
        files=[of,cf,historical,Path(__file__).resolve()]
        (tmp/'input-sha256.txt').write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(root)}\n' for f in sorted(files)))
        plots(a,matched,tmp)
        require(len(list(tmp.glob('*.csv')))==9 and len(list((tmp/'plots').glob('*.png')))==8,'output counts')
        require(not out.exists(),'output appeared during analysis');tmp.rename(out)
    finally:
        if tmp.exists(): shutil.rmtree(tmp)
    print(report);print('ANALYSIS PASS: 16 matched groups, 9 CSV tables, 8 plots');print('Output:',out)

if __name__=='__main__': main()
