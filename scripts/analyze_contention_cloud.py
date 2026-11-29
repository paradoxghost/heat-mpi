#!/usr/bin/env python3
"""Offline contention analysis and rank-level model evaluation. Never executes MPI."""
import csv
import hashlib
import itertools
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = Path('results/raw/cloud_contention_500steps')
STRONG = Path('results/raw/cloud_strong_scaling_500steps/measurements.csv')
PRED = Path('results/predictions_cloud/strong_scaling_predictions.csv')
NETWORK = Path('results/raw/cloud_network_20261129T134852588384Z/network_model.csv')
SERIAL = {h: Path('results/raw')/d/'summary.csv' for h,d in {
    'master':'cloud_serial_master_20261129T140144167638Z',
    'worker1':'cloud_serial_worker1_20261129T140635407277Z',
    'worker2':'cloud_serial_worker2_20261129T141107505954Z'}.items()}
SCRIPT = Path('scripts/analyze_contention_cloud.py')
ORIGINAL = Path('scripts/predict_performance_cloud.py')
OUT = Path('results/analysis/cloud_contention')
HOSTS = {'master':(1,2,4),'worker1':(1,2),'worker2':(1,2,4)}
NS = (512,2048,8192)
PS = (1,4,8,10)
MODELS = ('M0','M1','M2')
KEYS = ('N','P','placement','decomp')
BKEYS = ('host','N','concurrency','repetition')
BATCHES = {(h,n,c,r) for h,cs in HOSTS.items() for n in (1024,4096) for c in cs for r in (1,2,3)}
CONFIGS = set(itertools.product(NS,PS,('node','slot'),('strips','blocks')))


def require(ok,msg):
    if not ok: raise ValueError(msg)


def read(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))


def write(path,rows):
    require(bool(rows),f'Empty table: {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def near(a,b): return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-12)
def positive(x): return math.isfinite(x) and x>0
def cfg(r): return int(r['N']),int(r['P']),r['placement'],r['decomp']
def bkey(r): return r['host'],int(r['N']),int(r['concurrency']),int(r['repetition'])
def info(k): return dict(zip(KEYS,k))


def contention(root):
    metadata=json.loads((root/RAW/'experiment_metadata.json').read_text())
    require(metadata['steps']==500 and near(metadata['r'],.24) and metadata['case']=='2' and metadata['binding']=='none','Contention controls')
    require(len(metadata['configs'])==48 and {tuple(k) for k in metadata['configs']}==BATCHES,'Metadata matrix')
    batches=read(root/RAW/'batches.csv'); jobs=read(root/RAW/'measurements.csv')
    require(len(batches)==48 and {bkey(r) for r in batches}==BATCHES,'Batch coverage')
    expected_jobs={(*k,i) for k in BATCHES for i in range(k[2])}
    require(len(jobs)==102 and {(*bkey(r),int(r['job'])) for r in jobs}==expected_jobs,'Job coverage')
    byjob=defaultdict(list)
    for r in jobs:
        t,w=float(r['t_total']),float(r['wall_seconds'])
        require(positive(t) and positive(w) and w>=t,'Invalid job timing')
        byjob[bkey(r)].append(t)
    groups=defaultdict(list); batch_rows=[]
    for r in sorted(batches,key=bkey):
        k=bkey(r); h,n,c,rep=k; ts=byjob[k]
        t,lo,hi,wall,spread,q=(float(r[f]) for f in ('median_job_seconds','min_job_seconds','max_job_seconds','batch_wall_seconds','start_spread_seconds','aggregate_updates_per_second'))
        require(all(positive(x) for x in (t,lo,hi,wall,q)) and math.isfinite(spread) and 0<=spread<wall,'Batch timing')
        require(near(t,median(ts)) and near(lo,min(ts)) and near(hi,max(ts)) and wall>=hi,'Batch/job consistency')
        require(near(q,c*(n-1)**2*500/wall),'Throughput consistency')
        steal=float(r['vm_steal_percent']) if r['vm_steal_percent']!='' else None
        require(steal is None or (math.isfinite(steal) and 0<=steal<=100),'Steal percentage')
        b={**dict(zip(BKEYS,k)),'median_job_seconds':t,'min_job_seconds':lo,'max_job_seconds':hi,'batch_wall_seconds':wall,'start_spread_seconds':spread,'aggregate_updates_per_second':q,'vm_steal_percent':steal}
        groups[k[:-1]].append(b); batch_rows.append(b)
    summary={}
    for k,g in sorted(groups.items()):
        require(len(g)==3,'Batch replication')
        ts=[r['median_job_seconds'] for r in g]; qs=[r['aggregate_updates_per_second'] for r in g]; st=[r['vm_steal_percent'] for r in g if r['vm_steal_percent'] is not None]
        h,n,c=k
        summary[k]=dict(host=h,N=n,concurrency=c,repetitions=3,median_job_seconds=median(ts),min_batch_median=min(ts),max_batch_median=max(ts),spread_percent=100*(max(ts)-min(ts))/median(ts),median_aggregate_updates_per_second=median(qs),min_aggregate_updates_per_second=min(qs),max_aggregate_updates_per_second=max(qs),median_vm_steal_percent=median(st) if st else None)
    require(len(summary)==16,'Contention groups')
    for (h,n,c),s in summary.items():
        ref=summary[h,n,1]; s['contention_factor']=s['median_job_seconds']/ref['median_job_seconds']; s['throughput_gain']=s['median_aggregate_updates_per_second']/ref['median_aggregate_updates_per_second']; s['throughput_efficiency_percent']=100*s['throughput_gain']/c
    return batch_rows,summary


def factor_at(summary,h,n,c):
    if c in HOSTS[h]: return summary[h,n,c]['contention_factor']
    require(c==3 and HOSTS[h]==(1,2,4),f'Unsupported concurrency {h} {c}')
    return (summary[h,n,2]['contention_factor']+summary[h,n,4]['contention_factor'])/2


def factors(summary,h,c,nx,ny):
    n_equiv=1+math.sqrt(nx*ny)
    low,high=(factor_at(summary,h,n,c) for n in (1024,4096))
    weight=min(1,max(0,math.log(n_equiv/1024)/math.log(4096/1024)))
    return n_equiv,(low+high)/2,low+(high-low)*weight,('below' if n_equiv<1024 else 'above' if n_equiv>4096 else 'within')


def coefficients(root):
    network={}; compute={}
    for r in read(root/NETWORK):
        pair=tuple(sorted(r['pair'].split('_'))); v=tuple(float(r[f]) for f in ('latency_seconds','seconds_per_byte'))
        require(pair not in network and len(pair)==2 and all(math.isfinite(x) and x>=0 for x in v),'Network coefficient')
        network[pair]=v
    require(set(network)=={tuple(sorted(p)) for p in itertools.combinations_with_replacement(HOSTS,2)},'Network coverage')
    for h,p in SERIAL.items():
        for r in read(root/p):
            n=int(r['N']); t=float(r['median_seconds_per_update'])
            require((h,n) not in compute and positive(t),'Serial coefficient'); compute[h,n]=t
    require(all((h,n) in compute for h in HOSTS for n in NS),'Serial coverage')
    return compute,network


def local_size(interior,partitions,coordinate):
    q,r=divmod(interior,partitions); return q+int(coordinate<r)


def rank_model(k,px,py,mapping,compute,network,summary):
    n,p,placement,d=k; count=Counter(mapping); records=[]
    def cost(rank,neighbor,byte_count):
        if neighbor is None: return 0.
        ts,tw=network[tuple(sorted((mapping[rank],mapping[neighbor])))]
        return ts+byte_count*tw
    for rank,h in enumerate(mapping):
        x,y=rank%px,rank//px; nx=local_size(n-1,px,x); ny=local_size(n-1,py,y)
        comp=compute[h,n]*nx*ny
        rb=8*(n+1) if d=='strips' else 8*nx; cb=8*ny
        comm=2*max(cost(rank,rank-px if y>0 else None,rb),cost(rank,rank+px if y+1<py else None,rb))
        if d=='blocks': comm+=2*max(cost(rank,rank-1 if x>0 else None,cb),cost(rank,rank+1 if x+1<px else None,cb))
        eq,f1,f2,region=factors(summary,h,count[h],nx,ny)
        a={**info(k),'rank':rank,'machine':h,'concurrency':count[h],'nx':nx,'ny':ny,'equivalent_N':eq,'workload_region':region,'interpolated_concurrency':count[h] not in HOSTS[h],'M1_factor':f1,'M2_factor':f2,'communication_seconds':comm*500}
        for m,f in zip(MODELS,(1.,f1,f2)):
            a[m+'_comp_seconds']=comp*f*500; a[m+'_total_seconds']=(comp*f+comm)*500
        records.append(a)
    return records


def model_eval(root,summary):
    compute,network=coefficients(root)
    pred=read(root/PRED); require(len(pred)==120 and len({cfg(r) for r in pred})==120,'Original prediction coverage')
    ref={cfg(r):r for r in pred}; raw=read(root/STRONG)
    expected={(*k,i) for k in CONFIGS for i in (1,2,3)}
    require(len(raw)==144 and {(*cfg(r),int(r['repetition'])) for r in raw}==expected,'Strong scaling coverage')
    groups=defaultdict(list)
    for r in raw:
        k=cfg(r); require(r['case']=='2' and int(r['steps'])==500 and near(r['r'],.24) and positive(float(r['t_total'])),'Strong scaling controls')
        require(near(r['predicted_total'],ref[k]['predicted_total']),'Recorded prediction mismatch'); groups[k].append(r)
    result=[]; all_ranks=[]
    for k,g in sorted(groups.items()):
        n,p,placement,d=k; r=g[0]; px,py=int(r['px']),int(r['py']); mapping=r['rank_mapping'].split(';')
        require(px*py==p and px>0 and py>0 and len(mapping)==p and set(mapping)<=set(HOSTS),'Rank topology')
        require(all((int(v['px']),int(v['py']),v['rank_mapping'])==(px,py,r['rank_mapping']) for v in g),'Inconsistent mapping')
        expected_px=math.isqrt(p)
        while p%expected_px: expected_px-=1
        require((px,py)==((1,p) if d=='strips' else (expected_px,p//expected_px)),'Original decomposition mismatch')
        old=ref[k]; require((int(old['px']),int(old['py']),int(old['steps']))==(px,py,500),'Prediction topology mismatch')
        ranks=rank_model(k,px,py,mapping,compute,network,summary); all_ranks.extend(ranks)
        t=median(float(v['t_total']) for v in g); scope='local' if len(set(mapping))==1 else 'distributed'
        a={**info(k),'scope':scope,'rank_mapping':r['rank_mapping'],'median_measured_seconds':t,'min_measured_seconds':min(float(v['t_total']) for v in g),'max_measured_seconds':max(float(v['t_total']) for v in g)}
        for m in MODELS:
            b=max(ranks,key=lambda v:(v[m+'_total_seconds'],v[m+'_comp_seconds'],v['communication_seconds'],v['rank']))
            if m=='M0':
                require(near(b['M0_total_seconds'],old['predicted_total']),f'M0 reconstruction mismatch {k}')
                # Equal-cost ranks may tie; validate the archived rank independently.
                orig_rank=int(old['predicted_bottleneck_rank']); require(0<=orig_rank<p,'Original bottleneck rank')
                b=ranks[orig_rank]; require(b['machine']==old['predicted_bottleneck_machine'] and near(b['M0_total_seconds'],old['predicted_total']) and near(b['M0_comp_seconds'],old['predicted_comp']) and near(b['communication_seconds'],old['predicted_comm']),f'M0 archived bottleneck mismatch {k}')
            total=b[m+'_total_seconds']; a.update({m+'_predicted_seconds':total,m+'_comp_seconds':b[m+'_comp_seconds'],m+'_comm_seconds':b['communication_seconds'],m+'_bottleneck_rank':b['rank'],m+'_bottleneck_machine':b['machine'],m+'_signed_error_percent':100*(total/t-1),m+'_absolute_error_percent':100*abs(total/t-1)})
        result.append(a)
    require(len(result)==48 and len(all_ranks)==276,'Model evaluation coverage')
    return result,all_ranks


def metrics(rows):
    subsets=[('all',rows)]
    for scope in ('local','distributed'):
        subsets.append((scope,[r for r in rows if r['scope']==scope]))
    for n in NS:
        subsets.append((str(n),[r for r in rows if r['N']==n]))
        for scope in ('local','distributed'):
            subsets.append((f'{scope}_{n}',[r for r in rows if r['scope']==scope and r['N']==n]))
    out=[]
    for label,g in subsets:
        require(bool(g),'Empty error subset')
        for m in MODELS:
            e=[r[m+'_signed_error_percent'] for r in g]; a=list(map(abs,e)); old=[r['M0_absolute_error_percent'] for r in g]
            out.append(dict(subset=label,model=m,configurations=len(g),mean_absolute_relative_error_percent=mean(a),mean_signed_relative_error_percent=mean(e),median_absolute_relative_error_percent=median(a),maximum_absolute_relative_error_percent=max(a),improved_vs_M0=sum(x<y-1e-9 for x,y in zip(a,old)),worsened_vs_M0=sum(x>y+1e-9 for x,y in zip(a,old)),unchanged_vs_M0=sum(abs(x-y)<=1e-9 for x,y in zip(a,old))))
    return out


def plots(out,summary,rows,error):
    p=out/'plots'; p.mkdir()
    def save(fig,name):
        fig.tight_layout(); fig.savefig(p/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    for field,label,name in [('contention_factor','Per-process runtime / single-process runtime','contention_factor.png'),('throughput_gain','Aggregate throughput / single-process throughput','throughput_gain.png')]:
        fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,n in zip(axs,(1024,4096)):
            for h,cs in HOSTS.items(): ax.plot(cs,[summary[h,n,c][field] for c in cs],marker='o',label=h)
            if field=='throughput_gain': ax.plot([1,2,4],[1,2,4],'--',color='gray',label='ideal')
            else: ax.axhline(1,ls='--',color='gray')
            ax.set(title=f'N={n}',xlabel='Concurrent processes',xticks=[1,2,4]); ax.grid(alpha=.25)
        axs[0].set_ylabel(label); axs[1].legend(); save(fig,name)
    fig,ax=plt.subplots(figsize=(6,6))
    for m in MODELS: ax.scatter([r['median_measured_seconds'] for r in rows],[r[m+'_predicted_seconds'] for r in rows],label=m,alpha=.65,s=22)
    vals=[r['median_measured_seconds'] for r in rows]+[r[m+'_predicted_seconds'] for r in rows for m in MODELS]; lo,hi=min(vals),max(vals); ax.plot([lo,hi],[lo,hi],'k--',label='Exact prediction'); ax.set(xscale='log',yscale='log',xlabel='Measured median (s)',ylabel='Predicted runtime (s)'); ax.legend(); ax.grid(alpha=.2); save(fig,'predicted_vs_measured.png')
    fig,ax=plt.subplots(figsize=(10,4.8)); labels=['all','local','distributed']+[f'{s}_{n}' for n in NS for s in ('local','distributed')]; lookup={(r['subset'],r['model']):r for r in error}
    for i,m in enumerate(MODELS): ax.bar([j+(i-1)*.25 for j in range(len(labels))],[lookup[l,m]['mean_absolute_relative_error_percent'] for l in labels],width=.25,label=m)
    ax.set_xticks(range(len(labels)),[x.replace('_','\n') for x in labels],rotation=25,ha='right'); ax.set_ylabel('Mean absolute relative error (%)'); ax.legend(); ax.grid(axis='y',alpha=.2); save(fig,'model_error.png')
    fig,ax=plt.subplots(figsize=(9,4.5)); order=sorted(rows,key=lambda r:(r['N'],r['P'],r['placement'],r['decomp']));
    for m in MODELS: ax.plot(range(len(order)),[r[m+'_signed_error_percent'] for r in order],marker='.',label=m)
    ax.axhline(0,color='gray',ls='--'); ax.set(xlabel='Configuration index (ordered by N, P, placement, decomposition)',ylabel='Signed relative error (%)'); ax.legend(); ax.grid(alpha=.2); save(fig,'signed_error.png')


def analyze(root=ROOT):
    root=Path(root).resolve(); require(not (root/OUT).exists(),'Output exists; preserve it before reanalysis')
    paths=[RAW/'batches.csv',RAW/'measurements.csv',RAW/'experiment_metadata.json',STRONG,PRED,NETWORK,*SERIAL.values(),SCRIPT,ORIGINAL]
    before={str(p):digest(root/p) for p in paths}
    batches,summary=contention(root); rows,ranks=model_eval(root,summary); error=metrics(rows)
    print('M0 reconstructed against all 48 archived predictions: PASS')
    print('Validated 48 batches, 102 jobs, 16 contention groups, 144 MPI measurements, 48 model groups')
    parent=(root/OUT).parent; parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.contention-analysis-',dir=parent))
    try:
        for name,data in [('batch_summary.csv',batches),('contention_summary.csv',list(summary.values())),('rank_model_predictions.csv',ranks),('model_comparison.csv',rows),('model_error_summary.csv',error)]: write(temp/name,data)
        plots(temp,summary,rows,error)
        report=['CONTENTION AND MODEL EVALUATION','48 batches, 102 jobs; 16 groups, each with 3 independent batches.','Per-process statistic: median of batch medians. Throughput: median of measured batch throughputs.','M0 reconstructed from archived calibration, topology and original cost equations; all 48 archived predictions matched.','M1: arithmetic average of the two measured contention factors for the machine and concurrency.','M2: equivalent N=1+sqrt(nx*ny), log-N interpolation, endpoint clamping.','Both: linear interpolation for concurrency 3; no fitting to MPI observations.','Only computation is corrected; original communication and max-rank aggregation preserved.','Square serial workloads approximate rectangular MPI subdomains; correction is empirical, not causal proof.','Observed ranges are descriptive, not confidence intervals.','', 'CONTENTION FACTORS']
        for k,s in sorted(summary.items()): report.append(f'{k}: factor={s["contention_factor"]:.6f} throughput gain={s["throughput_gain"]:.6f} spread={s["spread_percent"]:.2f}%')
        report+=['','MODEL ERROR SUMMARY (percent; signed=(predicted/measured-1)*100)']
        for e in error: report.append(f'{e["subset"]:18} {e["model"]} n={e["configurations"]:2} MARE={e["mean_absolute_relative_error_percent"]:.4f} signed={e["mean_signed_relative_error_percent"]:.4f} median_abs={e["median_absolute_relative_error_percent"]:.4f} max_abs={e["maximum_absolute_relative_error_percent"]:.4f} improved={e["improved_vs_M0"]} worsened={e["worsened_vs_M0"]} unchanged={e["unchanged_vs_M0"]}')
        report+=['','WORKLOAD CORRECTION COVERAGE (rank/configuration rows)',str(dict(Counter(r['workload_region'] for r in ranks))),f'Interpolated concurrency rows: {sum(r["interpolated_concurrency"] for r in ranks)}/{len(ranks)}', 'Bottleneck rank changes: '+', '.join(f'{m}={sum(r[m+"_bottleneck_rank"]!=r["M0_bottleneck_rank"] for r in rows)}/48' for m in MODELS[1:])]
        (temp/'analysis_report.txt').write_text('\n'.join(report)+'\n')
        require(all(digest(root/p)==v for p,v in before.items()),'Analysis input changed')
        (temp/'input-sha256.txt').write_text(''.join(f'{v}  {p}\n' for p,v in sorted(before.items())))
        require(len(list(temp.glob('*.csv')))==5 and len(list((temp/'plots').glob('*.png')))==5,'Output counts')
        temp.rename(root/OUT)
    except BaseException:
        shutil.rmtree(temp,ignore_errors=True); raise
    print('\n'.join(report)); print('ANALYSIS PASS: 48 batches, 102 jobs, 48 model groups, 5 CSV tables, 5 plots'); print('Output:',root/OUT)


if __name__=='__main__': analyze()
