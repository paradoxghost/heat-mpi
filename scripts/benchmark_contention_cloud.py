#!/usr/bin/env python3
"""Independent concurrent serial stencil jobs; no MPI halo exchanges."""
import argparse, concurrent.futures, csv, fcntl, hashlib, json, math, os, socket, statistics, subprocess, sys, threading, time
from pathlib import Path

HOSTS = {'master': ('heat-master', None, (1,2,4)), 'worker1': ('heat-worker-1','100.92.162.8',(1,2)), 'worker2': ('heat-worker-2','100.67.132.85',(1,2,4))}
SIZES = (1024,4096)
STEPS = 500
HASH = '33ac882fbc028282c4a79a661754dd20a086deef0fa19ab9cb29fc85615f31f5'
CONFIGS = [(h,n,c,r) for h,(_,_,cs) in HOSTS.items() for n in SIZES for r in (1,2,3) for c in (cs if r%2 else cs[::-1])]

def require(ok, msg):
    if not ok: raise ValueError(msg)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cpu():
    return [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]

def parse(text,n):
    lines=[l for l in text.splitlines() if l.startswith('decomp=serial ')]
    require(len(lines)==1,'expected one serial summary')
    f=dict(t.split('=',1) for t in lines[0].split())
    require(f['decomp']=='serial' and int(f['P'])==1 and f['case']=='2' and int(f['N'])==n and int(f['steps'])==STEPS and float(f['r'])==.24,'solver parameters')
    t=float(f['t_total']); comp=float(f['t_comp'])
    require(math.isfinite(t) and t>0 and math.isclose(t,comp,rel_tol=1e-10) and float(f['t_comm'])==0,'serial timing')
    return t

def worker(h,n,c,r, binary=None, expected_hash=HASH):
    name,_,cs=HOSTS[h]
    require(socket.gethostname()==name,'unexpected worker hostname')
    require(n in SIZES and c in cs and r in (1,2,3),'invalid configuration')
    binary=binary or Path.home()/'heat-mpi-cloud-builds/baseline-build/heat'
    require(digest(binary)==expected_hash,'binary hash mismatch')
    affinity=sorted(os.sched_getaffinity(0))
    require(len(affinity)>=c,'insufficient available CPUs')
    cmd=[str(binary),'--case','2','--N',str(n),'--r','0.24','--steps',str(STEPS),'--decomp','serial']
    gate=threading.Barrier(c)
    before=cpu()
    def run(i):
        gate.wait(timeout=30)
        start=time.monotonic_ns()
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=600)
        end=time.monotonic_ns()
        require(p.returncode==0,f'job {i} failed: {p.stdout}')
        return dict(job=i,start_ns=start,end_ns=end,output=p.stdout,t_total=parse(p.stdout,n))
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as pool:
        jobs=list(pool.map(run,range(c)))
    after=cpu()
    result=dict(host=h,hostname=name,N=n,concurrency=c,repetition=r,command=cmd,binary_sha256=expected_hash,affinity=affinity,cpu_before=before,cpu_after=after,meminfo=Path('/proc/meminfo').read_text(),jobs=jobs)
    validate(result,(h,n,c,r),expected_hash)
    return result

def validate(a,k,expected_hash=HASH):
    h,n,c,r=k
    require((a['host'],a['N'],a['concurrency'],a['repetition'])==k and a['hostname']==HOSTS[h][0],'batch identity')
    require(a['binary_sha256']==expected_hash and len(a['affinity'])>=c,'batch provenance')
    require(a['command'][1:]==['--case','2','--N',str(n),'--r','0.24','--steps',str(STEPS),'--decomp','serial'],'recorded command')
    jobs=a['jobs']; require(len(jobs)==c and {j['job'] for j in jobs}==set(range(c)),'job identities')
    for j in jobs:
        require(parse(j['output'],n)==j['t_total'],'log timing mismatch')
        require(j['end_ns']>j['start_ns'] and (j['end_ns']-j['start_ns'])/1e9>=j['t_total'],'wall interval')
    require(max(j['start_ns'] for j in jobs)<min(j['end_ns'] for j in jobs),'jobs did not overlap in wall time')
    require(len(a['cpu_before'])==len(a['cpu_after'])==8 and all(y>=x for x,y in zip(a['cpu_before'],a['cpu_after'])),'CPU counters')
    return a

def name(k):
    h,n,c,r=k
    return f'{h}_N{n}_C{c}_rep{r}.json'

def atomic(path,text):
    tmp=path.with_suffix(path.suffix+'.partial'); tmp.write_text(text); tmp.replace(path)

def save_csv(out):
    rows=[]; batches=[]
    for k in CONFIGS:
        path=out/name(k)
        if not path.exists(): continue
        a=validate(json.loads(path.read_text()),k)
        h,n,c,r=k; jobs=a['jobs']; times=[j['t_total'] for j in jobs]
        span=(max(j['end_ns'] for j in jobs)-min(j['start_ns'] for j in jobs))/1e9
        start_spread=(max(j['start_ns'] for j in jobs)-min(j['start_ns'] for j in jobs))/1e9
        delta=[y-x for x,y in zip(a['cpu_before'],a['cpu_after'])]
        for j in jobs:
            rows.append(dict(host=h,N=n,concurrency=c,repetition=r,job=j['job'],t_total=j['t_total'],wall_seconds=(j['end_ns']-j['start_ns'])/1e9))
        batches.append(dict(host=h,N=n,concurrency=c,repetition=r,median_job_seconds=statistics.median(times),min_job_seconds=min(times),max_job_seconds=max(times),batch_wall_seconds=span,start_spread_seconds=start_spread,aggregate_updates_per_second=c*(n-1)**2*STEPS/span,vm_steal_percent=100*delta[7]/sum(delta) if sum(delta)>0 else ''))
    for filename,data in [('measurements.csv',rows),('batches.csv',batches)]:
        if not data: continue
        path=out/filename; tmp=path.with_suffix('.csv.partial')
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
        tmp.replace(path)
    return len(batches),len(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--pilot',action='store_true'); p.add_argument('--worker',nargs=4,metavar=('HOST','N','C','REP')); args=p.parse_args()
    if args.worker:
        h,n,c,r=args.worker; print(json.dumps(worker(h,int(n),int(c),int(r)))); return
    root=Path(__file__).resolve().parents[1]; os.chdir(root)
    def git(*a): return subprocess.check_output(['git',*a],text=True).strip()
    require(socket.gethostname()=='heat-master' and git('branch','--show-current')=='optimization/cloud-cluster','wrong machine/branch')
    subprocess.run(['git','diff','--exit-code'],check=True); subprocess.run(['git','diff','--cached','--exit-code'],check=True)
    require(git('ls-files','--error-unmatch',str(Path(__file__).relative_to(root))),'untracked script')
    for study in ('cloud_strong_scaling','cloud_weak_scaling','cloud_halo_modes','cloud_transport'):
        for path in (f'results/verification/{study}/sha256.txt',f'results/analysis/{study}/input-sha256.txt'):
            subprocess.run(['sha256sum','-c',path],stdout=subprocess.DEVNULL,check=True)
    build=Path.home()/'heat-mpi-cloud-builds'; lock=(build/'cloud-contention.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    out=root/'results/raw/cloud_contention_500steps'; out.mkdir(parents=True,exist_ok=True)
    metadata=dict(benchmark_commit=git('rev-parse','HEAD'),script_sha256=digest(__file__),baseline_binary_sha256=HASH,configs=[list(k) for k in CONFIGS],steps=STEPS,r=.24,case='2',binding='none',method='independent concurrent serial processes; one VM at a time')
    meta=out/'experiment_metadata.json'
    if meta.exists(): require(json.loads(meta.read_text())==metadata,'metadata changed')
    else:
        require(not list(out.glob('*_rep*.json')),'existing batches without metadata'); atomic(meta,json.dumps(metadata,indent=2)+'\n')
    selected=[k for k in CONFIGS if k[0]=='master' and k[1]==1024 and k[2] in (1,4) and k[3]==1] if args.pilot else CONFIGS
    for k in selected:
        h,n,c,r=k; path=out/name(k)
        if path.exists(): validate(json.loads(path.read_text()),k); print('SKIP',path.name,flush=True); continue
        print('RUN',k,flush=True)
        if h=='master': a=worker(*k)
        else:
            result=subprocess.run(['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=10','kassisvito@'+HOSTS[h][1],'python3','-','--worker',h,str(n),str(c),str(r)],input=Path(__file__).read_text(),text=True,capture_output=True,timeout=660)
            require(result.returncode==0,result.stderr); a=json.loads(result.stdout)
        validate(a,k); atomic(path,json.dumps(a,indent=2)+'\n'); counts=save_csv(out)
        print(f'PASS {counts[0]}/48 batches; {counts[1]}/102 jobs; median={statistics.median(j["t_total"] for j in a["jobs"]):.6f}s',flush=True)
    b,j=save_csv(out); print(f'TOTAL SAVED: {b}/48 batches, {j}/102 jobs')
    if not args.pilot: require((b,j)==(48,102),'incomplete campaign')
    else: require((b,j)==(2,5),'unexpected pilot count')
    print('CLOUD CONTENTION BENCHMARK: PASS')

if __name__=='__main__': main()
