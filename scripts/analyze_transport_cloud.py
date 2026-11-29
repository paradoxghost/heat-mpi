#!/usr/bin/env python3
"""Offline analysis of the controlled transport experiment; no MPI execution."""
import csv
import hashlib
import itertools
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('results/raw/cloud_transport_500steps/measurements.csv')
META = RAW.parent / 'experiment_metadata.json'
OUT = Path('results/analysis/cloud_transport')
SCRIPT = Path('scripts/analyze_transport_cloud.py')
HISTORY = {
    'original baseline': Path('results/raw/strong_scaling_500steps/measurements.csv'),
    'cloud baseline': Path('results/raw/cloud_strong_scaling_500steps/measurements.csv'),
    'original halo': Path('results/raw/halo_modes_500steps/measurements.csv'),
    'cloud halo': Path('results/raw/cloud_halo_modes_500steps/measurements.csv'),
}
KEYS = ('N','P','placement','decomp')
BASE = [(2048,4,p,d) for p in ('slot','node') for d in ('strips','blocks')] + [(8192,4,'slot','blocks')] + [(8192,10,'slot',d) for d in ('strips','blocks')]
CONDS = [('blocking','tcp'),('overlap','tcp'),('blocking','shared'),('overlap','shared')]
LABELS = ['TCP blocking','TCP overlap','Shared blocking','Shared overlap']
COLORS = ['#667085','#4477aa','#ee7733','#228833']
REPS = (1,2,3)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def write(path,rows):
    require(bool(rows),f'Empty table {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def cfg(r): return int(r['N']),int(r['P']),r['placement'],r['decomp']
def info(c): return dict(zip(KEYS,c))
def near(a,b): return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)

def gains(tb,to,sb,so):
    return dict(transport_blocking_gain=tb/sb,transport_overlap_gain=to/so,tcp_overlap_gain=tb/to,shared_overlap_gain=sb/so,combined_gain=tb/so,interaction_factor=to*sb/(tb*so))

def analyze(root=ROOT):
    require(not (root/OUT).exists(),'Output exists; preserve it before reanalysis')
    paths=[RAW,META,SCRIPT,*HISTORY.values()]
    before={str(p):digest(root/p) for p in paths}
    metadata=json.loads((root/META).read_text())
    require(metadata['pml']=='ob1' and metadata['transports']=={'tcp':'tcp,self','shared':'vader,tcp,self'},'Incorrect transport metadata')
    require({tuple(c) for c in metadata['base_configs']}==set(BASE) and len(metadata['base_configs'])==7,'Incorrect base matrix')
    require(metadata['case']=='2' and metadata['steps']==500 and near(metadata['r'],.24) and metadata['repetitions']==3,'Incorrect metadata parameters')
    rows=read(root/RAW); expected={(*c,*cond,i) for c,cond,i in itertools.product(BASE,CONDS,REPS)}
    bykey={}; groups=defaultdict(list); topo={}; reference={}
    for r in read(root/HISTORY['cloud baseline']):
        c=cfg(r)
        if c not in BASE: continue
        v=(int(r['px']),int(r['py']),r['rank_mapping'])
        require(c not in reference or reference[c]==v,f'Historical topology mismatch {c}')
        reference[c]=v
    require(set(reference)==set(BASE),'Missing cloud topology reference')
    for r in rows:
        c=cfg(r); k=(*c,r['halo'],r['transport'],int(r['repetition']))
        require(k in expected and k not in bykey,f'Unexpected or duplicate key {k}')
        require(r['case']=='2' and int(r['steps'])==500 and near(r['r'],.24),f'Parameters {k}')
        px,py=int(r['px']),int(r['py']); hosts=r['rank_mapping'].split(';'); rank=int(r['slowest_rank'])
        v=(px,py,r['rank_mapping']); require(v==reference[c] and px*py==c[1] and px>0 and py>0,f'Topology {k}')
        require(len(hosts)==c[1] and 0<=rank<c[1] and hosts[rank]==r['slowest_machine'],f'Rank {k}')
        require(c not in topo or topo[c]==v,f'Inconsistent topology {k}'); topo[c]=v
        t,comp,comm,mc,mm=[float(r[x]) for x in ('t_total','t_comp_slowest','t_comm_slowest','t_comp','t_comm')]
        require(all(math.isfinite(x) and x>=0 for x in (t,comp,comm,mc,mm)) and t>0 and comp+comm<=t+max(1e-9,t*1e-9),f'Timing {k}')
        require(near(r['communication_percent'],100*comm/t),f'Communication {k}')
        bykey[k]=r; groups[k[:-1]].append(r)
    require(set(bykey)==expected and len(groups)==28,'Incomplete dataset')
    print('Validated 84 measurements, 28 groups, 7 base configurations')
    summary={}
    for c,cond in itertools.product(BASE,CONDS):
        k=(*c,*cond); g=sorted(groups[k],key=lambda r:(float(r['t_total']),int(r['repetition'])))
        ts=[float(r['t_total']) for r in g]; mr=g[1]; t=ts[1]; comp=float(mr['t_comp_slowest']); comm=float(mr['t_comm_slowest']); px,py,mapping=topo[c]
        summary[k]={**info(c),'halo':cond[0],'transport':cond[1],'scope':'local' if len(set(mapping.split(';')))==1 else 'distributed','repetitions':3,'median_seconds':t,'min_seconds':ts[0],'max_seconds':ts[-1],'spread_percent':100*(ts[-1]-ts[0])/t,'median_run_repetition':int(mr['repetition']),'median_run_comp':comp,'median_run_comm':comm,'median_run_other':max(0,t-comp-comm),'median_run_comm_pct':100*comm/t,'median_comm_pct':median(float(r['communication_percent']) for r in g),'px':px,'py':py,'rank_mapping':mapping,'slowest_rank':int(mr['slowest_rank']),'slowest_machine':mr['slowest_machine']}
    comparison=[]; paired=[]; paired_summary=[]; ranges=[]; interaction=[]
    for c in BASE:
        s=[summary[(*c,*cond)] for cond in CONDS]; tb,to,sb,so=[v['median_seconds'] for v in s]; g=gains(tb,to,sb,so)
        fastest=min(range(4),key=lambda i:s[i]['median_seconds'])
        comparison.append({**info(c),'scope':s[0]['scope'],'tcp_blocking_s':tb,'tcp_overlap_s':to,'shared_blocking_s':sb,'shared_overlap_s':so,**g,'combined_reduction_pct':100*(1-so/tb),'fastest_halo':CONDS[fastest][0],'fastest_transport':CONDS[fastest][1]})
        rp=[]
        for rep in REPS:
            ts=[float(bykey[(*c,*cond,rep)]['t_total']) for cond in CONDS]; v=gains(*ts)
            row={**info(c),'repetition':rep,**dict(zip(('tcp_blocking_s','tcp_overlap_s','shared_blocking_s','shared_overlap_s'),ts)),**v}; paired.append(row); rp.append(row)
        for field in g:
            vals=[r[field] for r in rp]
            paired_summary.append({**info(c),'metric':field,'ratio_of_medians':g[field],'median_of_paired_ratios':median(vals),'min_paired_ratio':min(vals),'max_paired_ratio':max(vals),'paired_above_one':sum(v>1 for v in vals),'paired_below_one':sum(v<1 for v in vals)})
        for label,a,b in [('transport_blocking',0,2),('transport_overlap',1,3),('tcp_overlap',0,1),('shared_overlap',2,3),('combined',0,3)]:
            x,y=s[a],s[b]
            ranges.append({**info(c),'comparison':label,'control_min':x['min_seconds'],'control_max':x['max_seconds'],'candidate_min':y['min_seconds'],'candidate_max':y['max_seconds'],'candidate_all_faster':y['max_seconds']<x['min_seconds'],'control_all_faster':x['max_seconds']<y['min_seconds']})
        interaction.append({**info(c),'combined_gain':g['combined_gain'],'multiplicative_individual_gain':g['transport_blocking_gain']*g['tcp_overlap_gain'],'interaction_factor':g['interaction_factor'],'paired_interaction_median':median(r['interaction_factor'] for r in rp),'paired_interaction_min':min(r['interaction_factor'] for r in rp),'paired_interaction_max':max(r['interaction_factor'] for r in rp)})
    best=[min((v for v in summary.values() if v['N']==n),key=lambda v:v['median_seconds']) for n in (2048,8192)]
    history=[]
    target=(8192,10,'slot','blocks')
    for label,path in HISTORY.items():
        g=[r for r in read(root/path) if cfg(r)==target and ('halo' not in label or r['halo']=='overlap')]
        require(len(g)==3 and {int(r['repetition']) for r in g}==set(REPS),f'Historical repetitions {label}')
        require(all(r['case']=='2' and int(r['steps'])==500 and near(r['r'],.24) for r in g),f'Historical parameters {label}')
        times=[float(r['t_total']) for r in g]; require(all(math.isfinite(t) and t>0 for t in times),f'Historical timings {label}')
        history.append({'campaign':label,**info(target),'median_seconds':median(times),'min_seconds':min(times),'max_seconds':max(times)})
    for cond,label in zip(CONDS,LABELS):
        s=summary[(*target,*cond)]; history.append({'campaign':'transport: '+label,**info(target),**{f:s[f] for f in ('median_seconds','min_seconds','max_seconds')}})
    variability=sorted(summary.values(),key=lambda v:-v['spread_percent'])
    tables={'mode_summary':list(summary.values()),'transport_comparisons':comparison,'paired_repetitions':paired,'paired_gain_summary':paired_summary,'observed_range_comparison':ranges,'interaction_summary':interaction,'best_configurations':best,'variability_summary':variability,'historical_comparison':history}
    labels=[f'{n} P{p}\n{m} {d}' for n,p,m,d in BASE]; xs=list(range(7))
    parent=(root/OUT).parent; parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.transport-analysis-',dir=parent) as temp:
        dest=Path(temp)/'output'; dest.mkdir(); plots=dest/'plots'; plots.mkdir()
        for name,data in tables.items(): write(dest/(name+'.csv'),data)
        def bar(name,title,ylabel,series,ref=False,log=False):
            fig,ax=plt.subplots(figsize=(12,5.6)); width=.8/len(series)
            for i,(label,values,error) in enumerate(series):
                ax.bar([x+(i-(len(series)-1)/2)*width for x in xs],values,width,label=label,yerr=error,capsize=3,color=COLORS[i%4])
            if ref: ax.axhline(1,color='black',ls='--',lw=1)
            if log: ax.set_yscale('log')
            ax.set_xticks(xs,labels,rotation=20,ha='right'); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(plots/(name+'.png'),dpi=150); plt.close(fig)
        def series_field(field): return [(label,[summary[(*c,*cond)][field] for c in BASE],None) for cond,label in zip(CONDS,LABELS)]
        series=[]
        for cond,label in zip(CONDS,LABELS):
            s=[summary[(*c,*cond)] for c in BASE]; t=[v['median_seconds'] for v in s]
            series.append((label,t,[[v['median_seconds']-v['min_seconds'] for v in s],[v['max_seconds']-v['median_seconds'] for v in s]]))
        bar('runtime','Transport runtimes: observed minimum and maximum','Seconds (log scale)',series,log=True)
        for name,fields in [('transport_gain',['transport_blocking_gain','transport_overlap_gain']),('overlap_gain',['tcp_overlap_gain','shared_overlap_gain']),('combined_interaction',['combined_gain','interaction_factor'])]:
            bar(name,name.replace('_',' ').title(),'Ratio of median runtimes',[(f.replace('_',' '),[r[f] for r in comparison],None) for f in fields],ref=True)
        bar('communication','Exposed MPI communication share','Percent of median-runtime slowest rank',series_field('median_run_comm_pct'))
        bar('variability','Observed runtime variability','(max - min) / median (%)',series_field('spread_percent'))
        fig,ax=plt.subplots(figsize=(12,6)); width=.2
        for i,cond in enumerate(CONDS):
            s=[summary[(*c,*cond)] for c in BASE]; xpos=[x+(i-1.5)*width for x in xs]; bottom=[0.]*7
            for field,label,color in [('median_run_comp','Computation','#4477aa'),('median_run_comm','Exposed MPI','#ee7733'),('median_run_other','Other','#999999')]:
                vals=[v[field] for v in s]; ax.bar(xpos,vals,width,bottom=bottom,label=label if i==0 else None,color=color); bottom=[a+b for a,b in zip(bottom,vals)]
        ax.set_xticks(xs,labels,rotation=20,ha='right'); ax.set_ylabel('Seconds'); ax.set_title('Same-rank timing breakdown (TB, TO, SB, SO within each group)'); ax.legend(); fig.tight_layout(); fig.savefig(plots/'timing_breakdown.png',dpi=150); plt.close(fig)
        fig,ax=plt.subplots(figsize=(11,5.5)); t=[r['median_seconds'] for r in history]; ax.bar(range(len(t)),t,yerr=[[v-r['min_seconds'] for v,r in zip(t,history)],[r['max_seconds']-v for v,r in zip(t,history)]],capsize=3); ax.set_xticks(range(len(t)),[r['campaign'] for r in history],rotation=30,ha='right'); ax.set_ylabel('Seconds'); ax.set_title('Historical matched N8192 P10 slot blocks (separate campaigns)'); fig.tight_layout(); fig.savefig(plots/'historical_comparison.png',dpi=150); plt.close(fig)
        report=['CONTROLLED CLOUD TRANSPORT: 84 runs, 28 groups, 42 transport pairs, 7 base configurations','All gains use ratios of medians unless explicitly paired. Ranges are observed, not confidence intervals.','Communication includes MPI waiting; stacked timing uses one rank of the median-runtime repetition.','Historical comparisons are descriptive across separate campaigns.','', 'TRANSPORT COMPARISONS']
        for r in comparison: report.append(f"{cfg(r)}: blocking gain={r['transport_blocking_gain']:.6f}x overlap transport gain={r['transport_overlap_gain']:.6f}x combined={r['combined_gain']:.6f}x interaction={r['interaction_factor']:.6f}; fastest={r['fastest_transport']} {r['fastest_halo']}")
        report+=['','BEST CONFIGURATIONS']+[f"{cfg(r)} {r['transport']} {r['halo']} {r['median_seconds']:.9f}s" for r in best]
        max_gain=max(comparison,key=lambda r:r['combined_gain']); report.append(f"Largest combined gain: {max_gain['combined_gain']:.6f}x {cfg(max_gain)}")
        report+=['','OBSERVED RANGE SEPARATION (candidate all faster)']+[f"{name}: {sum(r['candidate_all_faster'] for r in ranges if r['comparison']==name)}/7" for name in ('transport_blocking','transport_overlap','tcp_overlap','shared_overlap','combined')]
        report+=['','HIGHEST VARIABILITY']+[f"{cfg(r)} {r['transport']} {r['halo']}: {r['spread_percent']:.4f}%" for r in variability[:8]]
        report+=['','PAIRED TRANSPORT GAINS']+[f"{cfg(r)} {r['metric']}: ratio of medians={r['ratio_of_medians']:.6f} paired median={r['median_of_paired_ratios']:.6f} paired range=[{r['min_paired_ratio']:.6f}, {r['max_paired_ratio']:.6f}]" for r in paired_summary if r['metric'] in ('transport_blocking_gain','transport_overlap_gain')]
        (dest/'analysis_report.txt').write_text('\n'.join(report)+'\n')
        require(all(digest(root/p)==h for p,h in before.items()),'Input changed during analysis')
        (dest/'input-sha256.txt').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(before.items())))
        require(len(list(dest.glob('*.csv')))==9 and len(list(plots.glob('*.png')))==8,'Output count mismatch')
        dest.rename(root/OUT)
    print('\n'.join(report))
    print('ANALYSIS PASS: 84 runs, 28 groups, 42 transport pairs, 9 CSV tables, 8 plots')
    print('Output:',root/OUT)

if __name__=='__main__': analyze()
