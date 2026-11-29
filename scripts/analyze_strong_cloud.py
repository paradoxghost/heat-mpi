#!/usr/bin/env python3
"""Offline strong scaling comparison. Never invokes MPI or modifies raw inputs."""
import argparse
import hashlib
import itertools
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NS = [512, 2048, 8192]
PS = [1, 4, 8, 10]
KEYS = ['N', 'P', 'placement', 'decomp']
SERIES = list(itertools.product(['node', 'slot'], ['strips', 'blocks']))
ARCHS = ['original', 'cloud']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(a, b):
    return np.allclose(a, b, rtol=1e-9, atol=1e-10)


def interfaces(row):
    """Undirected neighboring rank interfaces, not packets or MPI calls."""
    m = row.rank_mapping.split(';')
    edges = []
    for rank in range(row.P):
        x, y = rank % row.px, rank // row.px
        if y+1 < row.py:
            edges.append((rank, rank+row.px))
        if row.decomp == 'blocks' and x+1 < row.px:
            edges.append((rank, rank+1))
    return len(edges), sum(m[a] != m[b] for a,b in edges)


def read_data(root, arch, inputs):
    cloud = arch == 'cloud'
    directory = root/'results/raw'/('cloud_strong_scaling_500steps' if cloud else 'strong_scaling_500steps')
    raw_file = directory/'measurements.csv'
    serial_file = root/'results/analysis'/('cloud_serial' if cloud else 'baseline')/'serial_summary.csv'
    pred_file = root/'results'/('predictions_cloud' if cloud else 'predictions')/'strong_scaling_predictions.csv'
    inputs.extend([raw_file, serial_file, pred_file])
    raw = pd.read_csv(raw_file)
    actual = list(raw[KEYS+['repetition']].itertuples(index=False,name=None))
    wanted = set(itertools.product(NS, PS if cloud else range(1,11), ['node','slot'], ['strips','blocks'], [1,2,3]))
    require(len(actual)==len(wanted) and set(actual)==wanted, f'{arch}: raw coverage')
    require((raw['case']==2).all() and (raw.steps==500).all() and close(raw.r,.24), f'{arch}: controls')
    num = ['t_total','t_comp','t_comm','t_comp_slowest','t_comm_slowest','communication_percent','predicted_total']
    require(np.isfinite(raw[num]).all().all() and (raw[num]>=0).all().all() and (raw[['t_total','predicted_total']]>0).all().all(), f'{arch}: timing values')
    require((raw.t_comp_slowest+raw.t_comm_slowest<=raw.t_total+np.maximum(1e-9,raw.t_total*1e-9)).all(),f'{arch}: timing sum')
    require(close(raw.communication_percent,100*raw.t_comm_slowest/raw.t_total),f'{arch}: comm share')
    require(((raw.px>0)&(raw.py>0)&(raw.px*raw.py==raw.P)).all(),f'{arch}: topology')
    for r in raw.itertuples():
        m=r.rank_mapping.split(';')
        require(len(m)==r.P and set(m)<={'master','worker1','worker2'},f'{arch}: mapping')
        require(0<=r.slowest_rank<r.P and m[r.slowest_rank]==r.slowest_machine,f'{arch}: slowest rank')
        require(r.decomp!='strips' or r.px==1,f'{arch}: strips topology')
        log=directory/f'N{r.N}_P{r.P:02d}_{r.placement}_{r.decomp}_rep{r.repetition}.txt'
        require(log.is_file() and log.stat().st_size>0,f'{arch}: missing/empty {log}')
    pred=pd.read_csv(pred_file)
    require(not pred.duplicated(KEYS).any(),f'{arch}: duplicate predictions')
    raw=raw.merge(pred[KEYS+['px','py','steps','predicted_total','predicted_comp','predicted_comm']],on=KEYS+['px','py','steps'],how='left',validate='many_to_one',suffixes=('','_reference'))
    require(close(raw.predicted_total,raw.predicted_total_reference),f'{arch}: prediction mismatch')
    require(np.isfinite(raw[['predicted_comp','predicted_comm']]).all().all() and (raw[['predicted_comp','predicted_comm']]>=0).all().all(),f'{arch}: prediction components')
    require(close(raw.predicted_total,raw.predicted_comp+raw.predicted_comm),f'{arch}: prediction sum')
    s=pd.read_csv(serial_file)
    s=s[(s.machine=='master')&s.N.isin(NS)]
    require(len(s)==3 and set(s.N)==set(NS) and (s.repetitions==3).all() and (s.steps==500).all() and close(s.r,.24),f'{arch}: serial controls')
    require(np.isfinite(s.median_seconds).all() and (s.median_seconds>0).all(),f'{arch}: serial timings')
    ref=s.set_index('N').median_seconds
    records=[]
    for key,g in raw.groupby(KEYS,sort=True):
        require(len(g)==3,f'{arch}: repetition count')
        for field in ['px','py','rank_mapping','predicted_total']:
            require(g[field].nunique()==1,f'{arch}: inconsistent {field} at {key}')
        t=g.t_total.median()
        row=g[g.t_total==t].sort_values('repetition').iloc[0]
        m=row.rank_mapping.split(';')
        edges,cross=interfaces(row)
        d=dict(zip(KEYS,key))
        d.update(repetitions=3,median_seconds=t,min_seconds=g.t_total.min(),max_seconds=g.t_total.max(),spread_percent=100*(g.t_total.max()-g.t_total.min())/t,
                 median_run_repetition=row.repetition,median_run_comp=row.t_comp_slowest,median_run_comm=row.t_comm_slowest,median_run_other=t-row.t_comp_slowest-row.t_comm_slowest,
                 median_run_comm_percent=row.communication_percent,median_comm_percent=g.communication_percent.median(),px=row.px,py=row.py,rank_mapping=row.rank_mapping,slowest_machine=row.slowest_machine,
                 master_ranks=m.count('master'),worker1_ranks=m.count('worker1'),worker2_ranks=m.count('worker2'),distributed=len(set(m))>1,halo_interfaces=edges,cross_machine_interfaces=cross,
                 serial_seconds=ref[row.N],predicted_total=row.predicted_total,predicted_comp=row.predicted_comp,predicted_comm=row.predicted_comm)
        records.append(d)
    a=pd.DataFrame(records)
    a['speedup']=a.serial_seconds/a.median_seconds
    a['efficiency']=a.speedup/a.P
    a['speedup_min']=a.serial_seconds/a.max_seconds
    a['speedup_max']=a.serial_seconds/a.min_seconds
    a['efficiency_min']=a.speedup_min/a.P
    a['efficiency_max']=a.speedup_max/a.P
    a['signed_model_error_percent']=100*(a.predicted_total/a.median_seconds-1)
    a['absolute_model_error_percent']=a.signed_model_error_percent.abs()
    a=a.merge(a[a.P==1][['N','placement','decomp','median_seconds']].rename(columns={'median_seconds':'mpi_p1_seconds'}),on=['N','placement','decomp'],validate='many_to_one')
    a['relative_to_p1']=a.mpi_p1_seconds/a.median_seconds
    if not cloud:
        historical=root/'results/analysis/baseline/strong_summary.csv'
        inputs.append(historical)
        h=pd.read_csv(historical)
        fields=['median_seconds','min_seconds','max_seconds','speedup','efficiency','median_run_comp','median_run_comm','predicted_total','absolute_model_error_percent']
        check=a.merge(h[KEYS+fields],on=KEYS,validate='one_to_one',suffixes=('','_historical'))
        require(len(check)==len(a)==len(h)==120,'original summary coverage')
        for f in fields:
            require(close(check[f],check[f+'_historical']),f'original historical disagreement: {f}')
    print(f'{arch}: {len(raw)} raw runs, {len(a)} groups validated',flush=True)
    return a


def ratio_table(data,dim,base,alt):
    idx=['architecture']+[k for k in KEYS if k!=dim]
    p=data.pivot(index=idx,columns=dim,values='median_seconds').reset_index()
    p['ratio_'+base+'_over_'+alt]=p[base]/p[alt]
    p['winner']=np.where(p[base]<p[alt],base,np.where(p[alt]<p[base],alt,'tie'))
    return p


def plot_all(data,matched,out):
    plots=out/'plots'; plots.mkdir()
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25})
    colors=['#4477AA','#228833','#CC6677','#AA3377']
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(plots/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close(fig)
    def group(a,n,pl,d):
        return a[(a.N==n)&(a.placement==pl)&(a.decomp==d)].sort_values('P')
    for n in NS:
        for metric,label,lo,hi,log in [
            ('median_seconds','Runtime (s)','min_seconds','max_seconds',True),
            ('speedup','Speedup vs own serial','speedup_min','speedup_max',False),
            ('efficiency','Efficiency (%)','efficiency_min','efficiency_max',False),
            ('median_run_comm_percent','Communication share of median run (%)',None,None,False),
            ('absolute_model_error_percent','Absolute model error (%)',None,None,False)]:
            fig,axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
            scale=100 if metric=='efficiency' else 1
            for ax,arch in zip(axes,ARCHS):
                a=data[data.architecture==arch]
                for (pl,d),color in zip(SERIES,colors):
                    g=group(a,n,pl,d)
                    ax.plot(g.P,scale*g[metric],'o-',color=color,label=f'{pl} / {d}')
                    if lo: ax.fill_between(g.P.to_numpy(),scale*g[lo].to_numpy(),scale*g[hi].to_numpy(),color=color,alpha=.12)
                if metric=='speedup': ax.plot(PS,PS,'--',color='gray',label='ideal')
                if metric=='efficiency': ax.axhline(100,linestyle='--',color='gray',label='ideal')
                if log: ax.set_yscale('log')
                ax.set(title=arch,xlabel='MPI processes',xticks=PS)
            axes[0].set_ylabel(label); axes[1].legend(fontsize=8)
            fig.suptitle(f'N={n} | {label}'+(' | shaded: observed min–max' if lo else ''))
            finish(fig,f'N{n}_{metric}')
        fig,ax=plt.subplots(figsize=(7.4,4.5))
        for (pl,d),color in zip(SERIES,colors):
            g=group(matched,n,pl,d)
            ax.plot(g.P,g.architecture_gain,'o-',color=color,label=f'{pl} / {d}')
        ax.axhline(1,color='gray',linestyle='--',label='equal runtime')
        ax.set(title=f'N={n} | direct architecture comparison',xlabel='MPI processes',ylabel='Original / cloud median runtime',xticks=PS,yscale='log')
        ax.legend(fontsize=8); finish(fig,f'N{n}_architecture_gain')
        fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
        for ax,arch in zip(axes,ARCHS):
            a=data[(data.architecture==arch)&(data.N==n)].sort_values(['P','placement','decomp'])
            x=np.arange(len(a)); labels=[f'{r.P}/{r.placement[0]}/{r.decomp[0]}' for r in a.itertuples()]
            ax.plot(x,a.median_seconds,'o',label='measured median'); ax.plot(x,a.predicted_total,'x',label='prediction')
            ax.set(yscale='log',title=arch,xticks=x,xticklabels=labels,xlabel='P / mapping initial / decomposition initial'); ax.tick_params(axis='x',rotation=60)
        axes[0].set_ylabel('Runtime (s)'); axes[1].legend(); fig.suptitle(f'N={n} | model versus measurement'); finish(fig,f'N{n}_model_overlay')
        fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
        for ax,arch in zip(axes,ARCHS):
            a=data[(data.architecture==arch)&(data.N==n)].sort_values(['P','placement','decomp'])
            x=np.arange(len(a)); bottom=np.zeros(len(a))
            for col,label in [('median_run_comp','Compute'),('median_run_comm','MPI / waiting'),('median_run_other','Other')]:
                v=100*a[col].to_numpy()/a.median_seconds.to_numpy(); ax.bar(x,v,bottom=bottom,label=label); bottom+=v
            ax.set(title=arch,ylabel='Median run time (%)'); ax.legend(fontsize=8,loc='upper right')
        axes[-1].set(xticks=x,xticklabels=labels,xlabel='P / mapping initial / decomposition initial'); fig.suptitle(f'N={n} | same-rank runtime breakdown'); finish(fig,f'N{n}_breakdown')
        for dim,base,alt in [('placement','node','slot'),('decomp','strips','blocks')]:
            table=ratio_table(data[data.N==n],dim,base,alt); col='ratio_'+base+'_over_'+alt
            fig,ax=plt.subplots(figsize=(7.4,4.5)); other='decomp' if dim=='placement' else 'placement'
            for (arch,value),g in table.groupby(['architecture',other]):
                g=g.sort_values('P'); ax.plot(g.P,g[col],'o-',label=f'{arch} / {value}')
            ax.axhline(1,color='gray',linestyle='--'); ax.set(title=f'N={n} | {dim} comparison',xlabel='MPI processes',ylabel=f'{base} / {alt} median runtime',xticks=PS,yscale='log'); ax.legend(fontsize=8); finish(fig,f'N{n}_{dim}_ratio')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    root=parser.parse_args().root.resolve(); dest=root/'results/analysis/cloud_strong_scaling'
    require(not dest.exists(),f'Output already exists: {dest}; refusing overwrite')
    inputs=[]; original=read_data(root,'original',inputs); cloud=read_data(root,'cloud',inputs)
    original=original[original.P.isin(PS)].copy()
    require(len(original)==len(cloud)==48,'matched group count')
    matched=original.merge(cloud,on=KEYS,validate='one_to_one',suffixes=('_original','_cloud'))
    require(len(matched)==48,'matched join coverage')
    matched['architecture_gain']=matched.median_seconds_original/matched.median_seconds_cloud
    matched['runtime_reduction_percent']=100*(1-1/matched.architecture_gain)
    matched['observed_ranges_overlap']=(matched.min_seconds_original<=matched.max_seconds_cloud)&(matched.min_seconds_cloud<=matched.max_seconds_original)
    matched['communication_share_change_pp']=matched.median_run_comm_percent_cloud-matched.median_run_comm_percent_original
    for kind in ['comp','comm']:
        a=matched[f'median_run_{kind}_original']; b=matched[f'median_run_{kind}_cloud']
        matched[f'{kind}_time_original_over_cloud']=np.divide(a.to_numpy(),b.to_numpy(),out=np.full(len(matched),np.nan),where=b.to_numpy()>0)
    data=pd.concat([original.assign(architecture='original'),cloud.assign(architecture='cloud')],ignore_index=True)
    best=data.loc[data.groupby(['architecture','N','distributed']).median_seconds.idxmin()].copy()
    model=data.groupby(['architecture','N','distributed']).agg(groups=('median_seconds','size'),mean_abs_error_pct=('absolute_model_error_percent','mean'),median_abs_error_pct=('absolute_model_error_percent','median'),max_abs_error_pct=('absolute_model_error_percent','max'),mean_signed_error_pct=('signed_model_error_percent','mean')).reset_index()
    variability=data.groupby(['architecture','N']).spread_percent.agg(['count','median','max']).reset_index()
    by_n=matched.groupby('N').architecture_gain.agg(['count','median','min','max']).reset_index()
    by_n['cloud_faster']=matched.groupby('N').architecture_gain.apply(lambda x:(x>1).sum()).to_numpy()
    by_n['original_faster']=matched.groupby('N').architecture_gain.apply(lambda x:(x<1).sum()).to_numpy()
    def fmt(a): return a.to_string(index=False,float_format=lambda x:f'{x:.4f}')
    report='\n'.join(['MATCHED STRONG SCALING: 48 groups / 144 runs per architecture','Original 360 raw runs validated; only P=1,4,8,10 compared.','Case 2, 500 steps, r=0.24; ranges are descriptive, not confidence intervals.','Speedup uses each architecture own master serial reference.','Gain > 1 means cloud is faster; hardware and network changed together.','MPI communication includes waiting; rank interfaces are logical edges, not packets.','Median runtime repetition supplies all additive timing components.','','ARCHITECTURE GAIN BY N',fmt(by_n),'','BEST CONFIGURATIONS (matched P only; local/distributed separate)',fmt(best[['architecture','N','distributed','P','placement','decomp','median_seconds','speedup','efficiency','spread_percent']]),'','MODEL ERROR (matched groups)',fmt(model),'','P=4 AND P=10 LARGE GRID DETAILS',fmt(data[(data.N==8192)&data.P.isin([4,10])][['architecture','P','placement','decomp','median_seconds','median_run_comp','median_run_comm','median_run_comm_percent','rank_mapping','cross_machine_interfaces']]),'','LARGEST CLOUD GAINS',fmt(matched.nlargest(5,'architecture_gain')[KEYS+['median_seconds_original','median_seconds_cloud','architecture_gain']]),'','SMALLEST CLOUD GAINS / REGRESSIONS',fmt(matched.nsmallest(5,'architecture_gain')[KEYS+['median_seconds_original','median_seconds_cloud','architecture_gain']])])+'\n'
    inputs.append(Path(__file__).resolve())
    manifest=''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n' for p in sorted(set(inputs)))
    temp=Path(tempfile.mkdtemp(prefix='.cloud_strong_analysis-',dir=dest.parent))
    try:
        tables={'cloud_strong_summary':cloud,'original_matched_summary':original,'matched_architecture_comparison':matched,'best_configurations':best,'model_error_summary':model,'placement_comparison':ratio_table(data,'placement','node','slot'),'decomposition_comparison':ratio_table(data,'decomp','strips','blocks'),'variability_summary':variability,'architecture_gain_summary':by_n}
        for name,table in tables.items(): table.to_csv(temp/(name+'.csv'),index=False)
        (temp/'analysis_report.txt').write_text(report); (temp/'input-sha256.txt').write_text(manifest)
        plot_all(data,matched,temp)
        require(len(list((temp/'plots').glob('*.png')))==30,'plot count')
        require(not dest.exists(),'output appeared during analysis'); temp.rename(dest)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True); raise
    print(report); print(f'ANALYSIS PASS: 48 matched groups, {len(tables)} CSV tables, 30 plots'); print(f'Output: {dest}')


if __name__=='__main__':
    main()
