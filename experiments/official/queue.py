"""Schedule independent official method entries; never mix their algorithms."""
import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
MODELS=('Llama-3.2-1B','Qwen2.5-1.5B','Llama-2-7b-hf','Qwen2.5-7B','Meta-Llama-3-8B')
LANES={'awq-gptq':('awq','gptq'),'omniquant':('omniquant',),'squeezellm':('squeezellm',)}

def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def sources(method):
    base=ROOT/'experiments/official'
    paths=[base/'common.py',base/'_source.py',base/method/'run.py',base/method/'adapter.py']
    if method=='squeezellm': paths += [base/method/n for n in ('cuda_backend.py','build_cuda.py','select_range.py')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def tasks(lane):
    result=[]
    for model in MODELS:
        for dataset in ('wikitext','c4'):
            if dataset=='wikitext':
                train=str(ROOT/'datasets/wikitext-2/wikitext-2-raw-v1/train-*.parquet')
                test=str(ROOT/'datasets/wikitext-2/wikitext-2-raw-v1/test-*.parquet');sampling='concat'
            else:
                train=str(ROOT/'datasets/c4/en/c4-train.00000-of-01024.json.gz')
                test=str(ROOT/'datasets/c4/en/c4-validation.00000-of-00008.json.gz');sampling='document'
            for method in LANES[lane]:
                tag='w4-sparse045-calib128x2048-eval4096' if method=='squeezellm' else 'w4-g128-calib128x2048-eval4096'
                output=ROOT/dataset/'official'/method/model/tag
                expected=dict(method=method,model=str(ROOT/'models'/model),calib_files=[train],eval_files=[test],
                    output_dir=str(output),cache_dir=str(ROOT/'cache/datasets'),device='cuda:0',dtype='bfloat16',
                    attn_implementation='sdpa',n_bit=4,nsamples=128,calib_seqlen=2048,calib_sampling=sampling,
                    sampling=sampling,eval_nsamples=128,seqlen=4096,stride=4096,text_column='text',seed=0,cpu_threads=4)
                argv=['--model',expected['model'],'--calib-files',train,'--eval-files',test,'--output-dir',str(output),
                      '--cache-dir',expected['cache_dir'],'--device','cuda:0','--dtype','bfloat16',
                      '--attn-implementation','sdpa','--n-bit','4','--nsamples','128','--calib-seqlen','2048',
                      '--calib-sampling',sampling,'--sampling',sampling,'--eval-nsamples','128',
                      '--seqlen','4096','--stride','4096','--text-column','text','--seed','0','--cpu-threads','4']
                if method=='squeezellm':
                    expected.update(quant_dtype='bfloat16',sensitivity_percent=.05,outlier_range=None,
                                    target_magnitude_percent=.4,kmeans_workers=8)
                    argv+=['--sensitivity-percent','0.05','--target-magnitude-percent','0.4','--kmeans-workers','8']
                else:
                    expected.update(quant_dtype='float16',group_size=128)
                    argv+=['--quant-dtype','float16','--group-size','128']
                if method=='omniquant':
                    expected.update(let=False,epochs=20,lwc_lr=.01)
                    argv+=['--epochs','20','--lwc-lr','0.01']
                elif method=='gptq':
                    expected.update(damp=.01,act_order=True,true_sequential=True,static_groups=True,symmetric=False)
                    argv+=['--damp','0.01','--act-order','--true-sequential','--static-groups','--no-symmetric']
                result.append(dict(key=f'{method}/{model}/{dataset}',method=method,model=model,dataset=dataset,
                    output=str(output),argv=argv,expected=expected,interface_sources=sources(method)))
    return result

def connection(path):
    con=sqlite3.connect(path,timeout=30);con.row_factory=sqlite3.Row
    return con

def validate(task):
    output=Path(task['output'])
    try:
        config=json.loads((output/'config.json').read_text())
        metrics=json.loads((output/'metrics.json').read_text())
        report=json.loads((output/'quantization.json').read_text())
        summary=json.loads((output/'summary.json').read_text())
        if config['arguments']!=task['expected']: return False,'arguments differ'
        if config['interface_sources']!=task['interface_sources']: return False,'interface source fingerprints differ'
        if summary['status']!='complete' or metrics['model_persisted'] is not False: return False,'not a completed metrics-only run'
        if not (math.isfinite(metrics['ppl']) and metrics['ppl']>0): return False,'invalid PPL'
        if (metrics['seqlen'],metrics['stride'],metrics['drop_last'],metrics['partial'])!=(4096,4096,True,False): return False,'evaluation protocol differs'
        if metrics['calibration']['input_shape']!=[128,2048]: return False,'calibration shape differs'
        if any(len(metrics[k])!=64 for k in ['input_ids_sha256']): return False,'missing evaluation token fingerprint'
        if len(metrics['calibration']['input_ids_sha256'])!=64: return False,'missing calibration fingerprint'
        if task['dataset']=='c4' and (metrics['input_shape']!=[128,4096] or metrics['num_predicted_tokens']!=128*4095): return False,'C4 sample protocol differs'
        if not metrics['official_sources']: return False,'missing author provenance'
        for repo in metrics['official_sources']:
            if not repo['commit'] or not repo['source_sha256']: return False,'missing author provenance'
            for name,digest in repo['source_sha256'].items():
                path=Path(repo['repository'])/name
                if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: return False,'author source has changed'
        if task['method']=='squeezellm':
            if report['inference_backend']!='official_squeezellm_cuda' or report['variant']!='dense_sparse' or not report['packed']: return False,'not official CUDA dense+sparse'
            if report['range_selection']['target_magnitude_percent']!=.4 or report['sensitivity_percent']!=.05: return False,'sparse parameters differ'
            binary=Path(report['cuda_extension']['binary'])
            if hashlib.sha256(binary.read_bytes()).hexdigest()!=report['cuda_extension']['binary_sha256']: return False,'CUDA binary has changed'
        return True,'compatible result exists'
    except (OSError,ValueError,TypeError,KeyError) as error:
        return False,str(error)

def register_tokens(task):
    """Require all four methods to see identical tokens for each model/dataset."""
    base=ROOT/'official_runs';base.mkdir(exist_ok=True)
    with (base/'data_fingerprints.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=base/'data_fingerprints.json'
        data=json.loads(path.read_text()) if path.exists() else {}
        metrics=json.loads((Path(task['output'])/'metrics.json').read_text())
        key=task['model']+'/'+task['dataset']
        actual={'calibration':metrics['calibration']['input_ids_sha256'],'evaluation':metrics['input_ids_sha256']}
        if key in data and data[key]!=actual:
            raise RuntimeError('Token fingerprints differ from another method: '+key)
        data[key]=actual
        temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)

def initialize(db,items):
    db.parent.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()
    with connection(db) as con:
        con.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        con.execute('CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY, ordinal INTEGER, spec TEXT, status TEXT, worker INTEGER, started TEXT, ended TEXT, code INTEGER, message TEXT, log TEXT)')
        previous=con.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if previous and previous['value']!=fingerprint:
            raise RuntimeError('Queue configuration changed. Stop this lane and review its queue.sqlite3; results are never overwritten.')
        con.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint',?)",(fingerprint,))
        for ordinal,task in enumerate(items):
            con.execute('INSERT OR IGNORE INTO jobs (key,ordinal,spec,status) VALUES (?,?,?,?)',
                        (task['key'],ordinal,json.dumps(task),'pending'))
        for row in con.execute("SELECT key,spec,status,worker FROM jobs WHERE status!='running'").fetchall():
            task=json.loads(row['spec'])
            if validate(task)[0]:
                register_tokens(task)
                con.execute("UPDATE jobs SET status='skipped',code=0,message='Compatible completed result',ended=? WHERE key=?",(now(),row['key']))
            elif row['status'] in ('complete','skipped'):
                con.execute("UPDATE jobs SET status='failed',message='Completed record now has missing or incompatible results',ended=? WHERE key=?",(now(),row['key']))

def alive(pid):
    if not pid: return False
    try:
        args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return b'experiments.official.queue' in args
    except OSError: return False

def reap(db):
    with connection(db) as con:
        for row in con.execute("SELECT key,worker FROM jobs WHERE status='running'").fetchall():
            if not alive(row['worker']):
                con.execute("UPDATE jobs SET status='failed',ended=?,message='Worker interrupted; use --retry-failed after checking logs' WHERE key=?",(now(),row['key']))

def gpu_busy(gpu):
    listing=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True)
    lookup={int(line.split(',')[0]):line.split(',')[1].strip() for line in listing.splitlines()}
    if gpu not in lookup: raise ValueError('GPU index is unavailable')
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    return any(line.split(',')[0].strip()==lookup[gpu] for line in active.splitlines())

def snapshot(db):
    with connection(db) as con:
        rows=[dict(row) for row in con.execute('SELECT key,status,started,ended,message,log FROM jobs ORDER BY ordinal')]
    data={'updated':now(),'counts':dict(Counter(row['status'] for row in rows)),'total':len(rows),'jobs':rows}
    path=db.parent/'status.json';temp=path.with_suffix(f'.{os.getpid()}.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)
    return data

def worker(db,lane,gpu):
    lock=(ROOT/'official_runs'/f'gpu-{gpu}.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (db.parent/'worker.pid').write_text(str(os.getpid()))
    child=None
    def terminate(signum,frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=20)
            except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL);child.wait()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
    print(f'{now()} lane={lane} GPU={gpu} worker={os.getpid()}',flush=True)
    while True:
        with connection(db) as con:
            row=con.execute("SELECT * FROM jobs WHERE status='pending' ORDER BY ordinal LIMIT 1").fetchone()
        if row is None: break
        task=json.loads(row['spec'])
        ok,reason=validate(task)
        if ok:
            register_tokens(task)
            with connection(db) as con: con.execute("UPDATE jobs SET status='skipped',code=0,ended=?,message=? WHERE key=?",(now(),reason,task['key']))
            snapshot(db);continue
        if (Path(task['output'])/'metrics.json').exists():
            with connection(db) as con: con.execute("UPDATE jobs SET status='failed',ended=?,message=? WHERE key=?",(now(),'Existing result is incompatible; not overwritten: '+reason,task['key']))
            snapshot(db);continue
        while gpu_busy(gpu):
            print(f'{now()} GPU {gpu} busy; waiting 30 seconds',flush=True);time.sleep(30)
        log=db.parent/'jobs'/(task['key'].replace('/','__')+'.log');log.parent.mkdir(exist_ok=True)
        with connection(db) as con:
            con.execute("UPDATE jobs SET status='running',worker=?,started=?,ended=NULL,message=NULL,log=? WHERE key=?",(os.getpid(),now(),str(log),task['key']))
        snapshot(db)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
            TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        command=[sys.executable,'-B','-u','-m','experiments.official.'+task['method']+'.run',*task['argv']]
        print(f'{now()} START {task["key"]}',flush=True)
        code=None
        try:
            with log.open('a',buffering=1) as stream:
                stream.write(now()+' '+json.dumps(command)+'\n')
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                code=child.wait();child=None
            ok,reason=validate(task)
            if code!=0: ok=False;reason='Process exited '+str(code)+'; see log'
            if ok: register_tokens(task)
            status='complete' if ok else 'failed'
        except Exception as error:
            status='failed';reason=repr(error)
        with connection(db) as con:
            con.execute('UPDATE jobs SET status=?,ended=?,code=?,message=? WHERE key=?',(status,now(),code,reason,task['key']))
        snapshot(db)
        print(f'{now()} {status.upper()} {task["key"]}: {reason}',flush=True)
    print(json.dumps(snapshot(db)['counts']),flush=True)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lane',choices=LANES)
    parser.add_argument('--gpu',type=int,choices=range(4))
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--retry-failed',action='store_true')
    args=parser.parse_args(argv)
    lanes=[args.lane] if args.lane else list(LANES)
    if args.plan:
        print(json.dumps({lane:tasks(lane) for lane in lanes},indent=2));return
    if not args.status and (args.lane is None or args.gpu is None): parser.error('--lane and --gpu are required')
    if not args.status and args.lane=='squeezellm':
        if not (ROOT/'cache/extensions/squeezellm/manifest.json').exists(): parser.error('Build SqueezeLLM official CUDA first')
    if args.status:
        result={}
        for lane in lanes:
            db=ROOT/'official_runs'/lane/'queue.sqlite3';initialize(db,tasks(lane));reap(db)
            result[lane]=snapshot(db)
        print(json.dumps(result,indent=2));return
    db=ROOT/'official_runs'/args.lane/'queue.sqlite3';initialize(db,tasks(args.lane));reap(db)
    if args.retry_failed:
        with connection(db) as con: con.execute("UPDATE jobs SET status='pending',worker=NULL WHERE status='failed'")
    pidfile=db.parent/'worker.pid'
    if args.detach:
        if pidfile.exists() and alive(int(pidfile.read_text())):
            print('Already running worker PID='+pidfile.read_text());return
        command=[sys.executable,'-B','-u','-m','experiments.official.queue','--lane',args.lane,'--gpu',str(args.gpu)]
        with (db.parent/'worker.log').open('a') as stream:
            process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'Started {args.lane}: PID={process.pid}, GPU={args.gpu}, log={db.parent/"worker.log"}');return
    worker(db,args.lane,args.gpu)

if __name__=='__main__': main()

