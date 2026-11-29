#!/usr/bin/env python3
"""Offline matched halo comparison. Never runs MPI or modifies input files."""
import csv
import hashlib
import itertools
import json
import math
import tempfile
from pathlib import Path
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ORIG = Path('results/raw/halo_modes_500steps/measurements.csv')
CLOUD = Path('results/raw/cloud_halo_modes_500steps/measurements.csv')
HIST = Path('results/analysis/halo_modes')
SERIAL = Path('results/raw/serial_master_20261128T231710718077Z/measurements.csv')
OUT = Path('results/analysis/cloud_halo_modes')
MODES = ('blocking', 'nonblocking', 'overlap')
CONFIGS = [(n,4,p,d) for n in (2048,8192) for p in ('slot','node') for d in ('strips','blocks')] + [(8192,8,p,'blocks') for p in ('node','slot')] + [(8192,10,'slot',d) for d in ('strips','blocks')]
ARCHES = ('original','cloud')
KEYS = ('N','P','placement','decomp')

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def write(path, rows):
    require(bool(rows), f'Empty output {path}')
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def near(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)

def config(r):
    return int(r['N']),int(r['P']),r['placement'],r['decomp']

def info(c):
    return dict(zip(KEYS,c))

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def summarize(path, arch):
    rows=read(path); seen=set(); groups=defaultdict(list); topo={}
    expected={(*c,m,i) for c,m,i in itertools.product(CONFIGS,MODES,(1,2,3))}
    for r in rows:
        c=config(r); n,p,placement,decomp=c; m=r['halo']; rep=int(r['repetition']); k=(*c,m,rep)
        require(k in expected and k not in seen, f'{arch}: invalid key {k}'); seen.add(k)
        require(r['case']=='2' and int(r['steps'])==500 and near(r['r'],.24), f'{arch}: parameters {k}')
        px,py=int(r['px']),int(r['py']); hosts=r['rank_mapping'].split(';')
        require(px>0 and py>0 and px*py==p and (decomp!='strips' or px==1), f'{arch}: topology {k}')
        require(len(hosts)==p and set(hosts)<={'master','worker1','worker2'}, f'{arch}: mapping {k}')
        require(len(set(hosts))==(1 if p==4 and placement=='slot' else 3), f'{arch}: host count {k}')
        sr=int(r['slowest_rank']); require(0<=sr<p and hosts[sr]==r['slowest_machine'],f'{arch}: slowest rank {k}')
        t,comp,comm,mc,mm=[float(r[x]) for x in ('t_total','t_comp_slowest','t_comm_slowest','t_comp','t_comm')]
        require(all(math.isfinite(v) and v>=0 for v in (t,comp,comm,mc,mm)) and t>0 and comp+comm<=t+max(1e-9,t*1e-9),f'{arch}: timing {k}')
        require(near(r['communication_percent'],100*comm/t),f'{arch}: communication {k}')
        v=(px,py,r['rank_mapping']); require(c not in topo or topo[c]==v,f'{arch}: inconsistent topology {k}'); topo[c]=v
        groups[(*c,m)].append(r)
    require(seen==expected and len(rows)==108 and len(groups)==36,f'{arch}: incomplete matrix')
    summary={}
    for c in CONFIGS:
        for m in MODES:
            g=sorted(groups[(*c,m)],key=lambda r:(float(r['t_total']),int(r['repetition'])))
            ts=[float(r['t_total']) for r in g]; mr=g[1]; t=ts[1]
            comp=float(mr['t_comp_slowest']); comm=float(mr['t_comm_slowest']); px,py,mapping=topo[c]
            summary[(*c,m)]={**info(c),'halo':m,'repetitions':3,'median_seconds':t,'min_seconds':ts[0],'max_seconds':ts[2],
                'median_comm_percent':median(float(r['communication_percent']) for r in g),
                'median_exposed_comm_seconds':median(float(r['t_comm_slowest']) for r in g),
                'median_comp_seconds':median(float(r['t_comp_slowest']) for r in g),
                'median_run_repetition':int(mr['repetition']),'median_run_comp':comp,'median_run_comm':comm,'median_run_other':t-comp-comm,
                'median_run_comm_percent':100*comm/t,'spread_percent':100*(ts[2]-ts[0])/t,
                'px':px,'py':py,'rank_mapping':mapping,'slowest_machine':mr['slowest_machine'],'scope':'distributed' if ';' in mapping and len(set(mapping.split(';')))>1 else 'local','architecture':arch}
    print(f'{arch}: 108 rows, 36 groups validated')
    return summary,topo

def compare_modes(summary):
    out={}
    for c in CONFIGS:
        b,nb,o=[summary[(*c,m)] for m in MODES]; bt,nt,ot=[x['median_seconds'] for x in (b,nb,o)]
        out[c]={**info(c),'blocking_seconds':bt,'nonblocking_seconds':nt,'overlap_seconds':ot,
          'nonblocking_speedup':bt/nt,'overlap_speedup':bt/ot,'overlap_vs_nonblocking':nt/ot,
          'nonblocking_reduction_percent':100*(1-nt/bt),'overlap_reduction_percent':100*(1-ot/bt),
          'nonblocking_all_faster_than_blocking':nb['max_seconds']<b['min_seconds'],
          'overlap_all_faster_than_blocking':o['max_seconds']<b['min_seconds'],
          'overlap_all_faster_than_nonblocking':o['max_seconds']<nb['min_seconds'],
          'fastest_mode':min(MODES,key=lambda m:summary[(*c,m)]['median_seconds']), 'scope':b['scope']}
    return out

def check_historical(summary, comparisons, root):
    refs=defaultdict(list)
    for r in read(root/SERIAL): refs[int(r['N'])].append(float(r['t_total']))
    require(all(len(refs[n])==3 for n in (2048,8192)), 'Missing historical serial repetitions')
    def check(actual, expected, label):
        require(len(actual)==len(expected),f'{label}: row count')
        seen=set()
        for k,r in actual:
            require(k in expected and k not in seen,f'{label}: key {k}'); seen.add(k)
            for f,v in r.items():
                e=expected[k][f]
                ok=str(e)==v if isinstance(e,(bool,str)) else near(e,v)
                require(ok,f'{label}: {k} {f}: {v} != {e}')
    expected={k:{**s,'serial_reference_seconds':median(refs[k[0]]),'speedup_vs_historical_serial':median(refs[k[0]])/s['median_seconds']} for k,s in summary.items()}
    check([((*config(r),r['halo']),r) for r in read(root/HIST/'mode_summary.csv')],expected,'Historical mode summary')
    check([(config(r),r) for r in read(root/HIST/'mode_comparisons.csv')],comparisons,'Historical mode comparisons')
    print('Historical summary and comparisons: 36/36 + 12/12 rows, all columns agree')

def analyze(root=ROOT):
    paths=[ORIG,CLOUD,HIST/'mode_summary.csv',HIST/'mode_comparisons.csv',SERIAL,Path('scripts/analyze_halo_modes_cloud.py')]
    before={str(p):digest(root/p) for p in paths}
    require(not (root/OUT).exists(),'Output already exists; preserve it before reanalysis')
    s={}; topo={}; modes={}
    for a,path in zip(ARCHES,(ORIG,CLOUD)):
        s[a],topo[a]=summarize(root/path,a); modes[a]=compare_modes(s[a])
    require(topo['original']==topo['cloud'],'Unmatched topology or rank placement')
    check_historical(s['original'],modes['original'],root)
    matched=[]; combined=[]; scope=[]
    for c in CONFIGS:
        o=modes['original'][c]; cl=modes['cloud'][c]
        for m in MODES:
            a,b=[s[x][(*c,m)] for x in ARCHES]; ta,tb=a['median_seconds'],b['median_seconds']
            matched.append({**info(c),'halo':m,'scope':a['scope'],'original_seconds':ta,'cloud_seconds':tb,'architecture_gain':ta/tb,'runtime_reduction_percent':100*(1-tb/ta),'cloud_all_faster':b['max_seconds']<a['min_seconds'],'original_all_faster':a['max_seconds']<b['min_seconds'],'original_median_run_comm_pct':a['median_run_comm_percent'],'cloud_median_run_comm_pct':b['median_run_comm_percent']})
        combined.append({**info(c),'scope':o['scope'],'original_blocking_seconds':o['blocking_seconds'],'cloud_blocking_seconds':cl['blocking_seconds'],'original_overlap_seconds':o['overlap_seconds'],'cloud_overlap_seconds':cl['overlap_seconds'],'original_overlap_gain':o['overlap_speedup'],'cloud_overlap_gain':cl['overlap_speedup'],'blocking_architecture_gain':o['blocking_seconds']/cl['blocking_seconds'],'overlap_architecture_gain':o['overlap_seconds']/cl['overlap_seconds'],'combined_gain':o['blocking_seconds']/cl['overlap_seconds'],'combined_reduction_percent':100*(1-cl['overlap_seconds']/o['blocking_seconds'])})
    for a in ARCHES:
        for loc in ('local','distributed','all'):
            g=[v for v in modes[a].values() if loc=='all' or v['scope']==loc]
            scope.append({'architecture':a,'scope':loc,'configurations':len(g),'median_nonblocking_gain':median(v['nonblocking_speedup'] for v in g),'median_overlap_gain':median(v['overlap_speedup'] for v in g),'overlap_beats_blocking':sum(v['overlap_speedup']>1 for v in g),'overlap_fastest':sum(v['fastest_mode']=='overlap' for v in g),'overlap_all_faster_than_blocking':sum(v['overlap_all_faster_than_blocking'] for v in g)})
    best=[min((v for v in s[a].values() if v['N']==n),key=lambda v:v['median_seconds']) for a in ARCHES for n in (2048,8192)]
    variability=sorted([v for a in ARCHES for v in s[a].values()],key=lambda v:-v['spread_percent'])
    tables={'original_mode_summary':list(s['original'].values()),'cloud_mode_summary':list(s['cloud'].values()),'original_mode_comparisons':list(modes['original'].values()),'cloud_mode_comparisons':list(modes['cloud'].values()),'matched_architecture_comparison':matched,'combined_gains':combined,'scope_summary':scope,'best_configurations':best,'variability_summary':variability}
    labels=[f'{n} P{p}\n{m} {d}' for n,p,m,d in CONFIGS]; xs=list(range(len(CONFIGS)))
    parent=(root/OUT).parent; parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.halo-analysis-',dir=parent) as tmp:
        dest=Path(tmp)/'output'; dest.mkdir(); plots=dest/'plots'; plots.mkdir()
        for name,rows in tables.items(): write(dest/(name+'.csv'),rows)
        def plot(name,title,ylabel,series,log=False,reference=False):
            fig,ax=plt.subplots(figsize=(13,6)); width=.8/len(series)
            for i,(label,vals,err) in enumerate(series):
                ax.bar([x+(i-(len(series)-1)/2)*width for x in xs],vals,width,label=label,yerr=err,capsize=2)
            if log: ax.set_yscale('log')
            if reference: ax.axhline(1,linestyle='--',color='black',linewidth=1)
            ax.set_xticks(xs,labels,rotation=35,ha='right'); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(plots/(name+'.png'),dpi=150); plt.close(fig)
        for a in ARCHES:
            series=[]
            for m in MODES:
                g=[s[a][(*c,m)] for c in CONFIGS]; vals=[v['median_seconds'] for v in g]; err=[[v['median_seconds']-v['min_seconds'] for v in g],[v['max_seconds']-v['median_seconds'] for v in g]]; series.append((m,vals,err))
            plot(a+'_runtime',a.title()+': halo runtimes and observed ranges','Seconds (log scale)',series,log=True)
        for metric in ('nonblocking_speedup','overlap_speedup','overlap_vs_nonblocking'):
            plot(metric,metric.replace('_',' ').title(),'Ratio of median runtimes',[(a,[modes[a][c][metric] for c in CONFIGS],None) for a in ARCHES],reference=True)
        plot('architecture_gain','Matched architecture gain by halo mode','Original / cloud runtime',[(m,[v['architecture_gain'] for v in matched if v['halo']==m],None) for m in MODES],log=True,reference=True)
        plot('combined_gain','Combined infrastructure and overlap gain','Original blocking / cloud overlap', [('combined',[v['combined_gain'] for v in combined],None)],log=True,reference=True)
        for a in ARCHES:
            plot(a+'_communication',a.title()+': exposed communication share','Communication (%) of median-runtime slowest rank',[(m,[s[a][(*c,m)]['median_run_comm_percent'] for c in CONFIGS],None) for m in MODES])
        plot('variability','Runtime variability across repetitions','Observed range / median (%)',[(a+' '+m,[s[a][(*c,m)]['spread_percent'] for c in CONFIGS],None) for a in ARCHES for m in MODES])
        # Stack only timing components from the same rank of the same median-runtime run.
        for a in ARCHES:
            fig,ax=plt.subplots(figsize=(14,6)); width=.25
            for i,m in enumerate(MODES):
                g=[s[a][(*c,m)] for c in CONFIGS]; xpos=[x+(i-1)*width for x in xs]; bottom=[0]*len(xs)
                for field,label,color in [('median_run_comp','computation','#4477aa'),('median_run_comm','exposed MPI','#ee7733'),('median_run_other','other','#999999')]:
                    vals=[max(0,v[field]) for v in g]; ax.bar(xpos,vals,width,bottom=bottom,color=color,label=label if i==0 else None); bottom=[x+y for x,y in zip(bottom,vals)]
            ax.set_xticks(xs,labels,rotation=35,ha='right'); ax.set_ylabel('Seconds'); ax.set_title(a.title()+': same-run timing (left to right: blocking, nonblocking, overlap)'); ax.legend(); fig.tight_layout(); fig.savefig(plots/(a+'_breakdown.png'),dpi=150); plt.close(fig)
        lines=['MATCHED HALO ANALYSIS: 216 runs, 36 matched mode groups, 12 base configurations','Case 2; 500 steps; r=0.24; three repetitions per mode.','Gains are ratios of medians; range separation is descriptive, not significance.','Exposed MPI includes posting/waiting and is not bytes or pure network time.','Hardware and network both changed; do not infer network-only causal effects.','Historical component medians need not sum; breakdown uses one median-runtime rank.','No MPI executions; input data unchanged.','', 'SCOPE SUMMARY']
        for r in scope: lines.append(str(r))
        lines.append('\nMATCHED OPTIMIZATION AND COMBINED GAINS')
        for r in combined: lines.append(f"{config(r)} original overlap={r['original_overlap_gain']:.6f}x cloud overlap={r['cloud_overlap_gain']:.6f}x blocking architecture={r['blocking_architecture_gain']:.6f}x overlap architecture={r['overlap_architecture_gain']:.6f}x combined={r['combined_gain']:.6f}x")
        lines.append('\nBEST CONFIGURATIONS')
        for r in best: lines.append(f"{r['architecture']} {config(r)} {r['halo']} {r['median_seconds']:.9f}s")
        for a in ARCHES:
            r=max(modes[a].values(),key=lambda r:r['overlap_speedup']); lines.append(f"{a} maximum overlap gain={r['overlap_speedup']:.6f}x {config(r)}")
        r=max(combined,key=lambda r:r['combined_gain']); lines.append(f"Maximum combined gain={r['combined_gain']:.6f}x {config(r)}")
        lines.append('\nARCHITECTURE WINS BY MODE')
        for m in MODES:
            g=[v for v in matched if v['halo']==m]; lines.append(f"{m}: cloud faster {sum(v['architecture_gain']>1 for v in g)}/12; original faster {sum(v['architecture_gain']<1 for v in g)}/12; median gain={median(v['architecture_gain'] for v in g):.6f}x")
        (dest/'analysis_report.txt').write_text('\n'.join(lines)+'\n')
        require(before=={str(p):digest(root/p) for p in paths},'Input changed during analysis')
        (dest/'input-sha256.txt').write_text(''.join(f'{h}  {p}\n' for p,h in sorted(before.items())))
        require(len(list(dest.glob('*.csv')))==9 and len(list(plots.glob('*.png')))==12,'Output inventory')
        dest.rename(root/OUT)
    print('\n'.join(lines)); print('ANALYSIS PASS: 36 matched mode groups, 12 base configurations, 9 CSV tables, 12 plots')
    print('Output:',root/OUT)

if __name__=='__main__':
    analyze()
