"""GPU2 queue for the fixed hybrid column-mixed experiment, five models x two datasets."""
import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
RUNTIME=Path(__file__).resolve().parent/'task_queue'
MODELS=('Llama-3.2-1B','Qwen2.5-1.5B','Llama-2-7b-hf','Qwen2.5-7B','Meta-Llama-3-8B')
TAG='hybrid-unweighted-gptq-hightolow-w346-r20-70-10-g128-rowsall-e5-lr0.001-n128-l2048-seed0-bf16-packed-ppl4096'

def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def tasks():
    items=[]
    for model in MODELS:
        for dataset in ('wikitext','c4'):
            if dataset=='wikitext':
                train=str(ROOT/'datasets/wikitext-2/wikitext-2-raw-v1/train-*.parquet')
                test=str(ROOT/'datasets/wikitext-2/wikitext-2-raw-v1/test-*.parquet');sampling='concat'
            else:
                train=str(ROOT/'datasets/c4/en/c4-train.00000-of-01024.json.gz')
                test=str(ROOT/'datasets/c4/en/c4-validation.00000-of-00008.json.gz');sampling='document'
            output=ROOT/dataset/'ours/column_mixed'/model/'hybrid'/TAG
            argv=['--model',str(ROOT/'models'/model),'--models-root',str(ROOT/'models'),
                '--calib-files',train,'--eval-files',test,'--output-dir',str(output),
                '--cache-dir',str(ROOT/'cache/datasets'),'--device','cuda:0','--dtype','bfloat16',
                '--attn-implementation','sdpa','--cpu-threads','4','--seed','0',
                '--nsamples','128','--calib-seqlen','2048','--calib-sampling',sampling,'--calib-augment','none',
                '--batch-size','1','--bits','3','4','6','--ratios','0.2','0.7','0.1','--target-avg-bits','4',
                '--group-size','128','--init-method','kmeans','--codebook-init-weighting','none',
                '--codebook-weighting','none','--codebook-rows','-1','--max-iters','50','--tol','0.00001',
                '--max-samples','262144','--chunk-size','65536','--min-ratio','0.0001',
                '--epochs','5','--lr','0.001','--max-grad-norm','1','--error-compensation','gptq',
                '--gptq-block-size','128','--gptq-damp-percent','0.01','--gptq-column-order','high-to-low',
                '--score-method','hybrid','--score-seed','0','--sampling',sampling,'--eval-nsamples','128',
                '--seqlen','4096','--stride','4096','--inference-format','packed']
            items.append(dict(key=model+'/'+dataset,model=model,dataset=dataset,output=str(output),argv=argv))
    return items

def connect(db):
    con=sqlite3.connect(db,timeout=30);con.row_factory=sqlite3.Row
    return con

def initialize():
    from experiments.ours.result_cache import source_hashes
    items=tasks();RUNTIME.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(json.dumps({'tasks':items,'sources':source_hashes()},sort_keys=True).encode()).hexdigest()
    db=RUNTIME/'queue.sqlite3'
    with connect(db) as con:
        con.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT)')
        con.execute('CREATE TABLE IF NOT EXISTS jobs (key TEXT PRIMARY KEY,ordinal INTEGER,spec TEXT,status TEXT,worker INTEGER,started TEXT,ended TEXT,code INTEGER,message TEXT,result_dir TEXT,ppl REAL,log TEXT)')
        previous=con.execute("SELECT value FROM meta WHERE key='fingerprint'").fetchone()
        if previous and previous['value']!=fingerprint:
            raise RuntimeError('队列参数或算法源码已改变；请先停止并检查队列，现有结果不会被覆盖。')
        con.execute("INSERT OR IGNORE INTO meta VALUES ('fingerprint',?)",(fingerprint,))
        for ordinal,task in enumerate(items):
            con.execute('INSERT OR IGNORE INTO jobs (key,ordinal,spec,status) VALUES (?,?,?,?)',(task['key'],ordinal,json.dumps(task),'pending'))
    (RUNTIME/'plan.json').write_text(json.dumps(items,ensure_ascii=False,indent=2))
    return db

def alive(pid):
    if not pid:return False
    try:return b'experiments.ours.queue' in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except OSError:return False

def reap(db):
    with connect(db) as con:
        for row in con.execute("SELECT key,worker FROM jobs WHERE status IN ('running','waiting_gpu')").fetchall():
            if not alive(row['worker']):
                con.execute("UPDATE jobs SET status='interrupted',ended=?,message='Worker interrupted; next launch resumes this unfinished task' WHERE key=?",(now(),row['key']))

def snapshot(db):
    with connect(db) as con:
        rows=[dict(row) for row in con.execute('SELECT key,status,ppl,result_dir,started,ended,message,log FROM jobs ORDER BY ordinal')]
    data={'updated':now(),'gpu':2,'counts':dict(Counter(r['status'] for r in rows)),'total':len(rows),'jobs':rows}
    path=RUNTIME/'status.json';temp=path.with_suffix(f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(path)
    return data

def probe_result(task):
    """CPU-only preflight, shared with the actual experiment's reuse rules."""
    import torch,transformers
    from experiments.ours import column_mixed as entry
    from experiments.ours import result_cache as cache
    args=entry.parse_args(task['argv']);entry._validate_args(args)
    source=entry.resolve_model_path(args.model,models_root=args.models_root)
    config=entry.AutoConfig.from_pretrained(str(source),local_files_only=True)
    dtype=entry._configured_dtype(config,args.dtype)
    current=cache.source_hashes();versions={'torch_version':str(torch.__version__),'transformers_version':transformers.__version__}
    parent=ROOT/task['dataset']/'ours/column_mixed'/task['model']
    possible=[]
    if parent.is_dir():
        for p in parent.rglob('metrics.json'):
            try:
                c=json.loads((p.parent/'config.json').read_text())
                m,_=cache.check_result(p.parent,args,source,dtype,c['calibration']['input_ids_sha256'],
                     c['evaluation']['input_ids_sha256'],current,versions)
                if m is not None:possible.append(p.parent)
            except (OSError,ValueError,KeyError,TypeError):pass
    if not possible:
        return {'state':'incompatible' if (Path(task['output'])/'metrics.json').exists() else 'missing',
                'reason':'No compatible completed result; partial attempts are not complete'}
    tokenizer=entry.load_tokenizer(str(source))
    calib,evaluation,_=entry._prepare_data(tokenizer,args)
    found=cache.find_completed(args,source,dtype,entry._hash_ids(calib),entry._hash_ids(evaluation),current,versions)
    if found is None:
        return {'state':'incompatible' if (Path(task['output'])/'metrics.json').exists() else 'missing',
                'reason':'Fresh token fingerprints do not match cached results'}
    folder,metrics=found
    return {'state':'complete','result_dir':str(folder),'ppl':metrics['ppl'],
            'calibration_hash':entry._hash_ids(calib),'evaluation_hash':entry._hash_ids(evaluation)}

def probe(task):
    parent=ROOT/task['dataset']/'ours/column_mixed'/task['model']
    if not parent.is_dir() or not next(parent.rglob('metrics.json'),None):return {'state':'missing'}
    log=RUNTIME/'logs'/(task['key'].replace('/','__')+'.probe.log');log.parent.mkdir(exist_ok=True)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    result=subprocess.run([sys.executable,'-B','-u','-m','experiments.ours.queue','--probe',task['key']],
                          cwd=ROOT,env=env,capture_output=True,text=True)
    with log.open('a') as stream:stream.write(now()+'\n'+result.stdout+result.stderr)
    records=[line[len('RESULT_PROBE '):] for line in result.stdout.splitlines() if line.startswith('RESULT_PROBE ')]
    if result.returncode or not records:raise RuntimeError('CPU result probe failed; see '+str(log))
    return json.loads(records[-1])

def set_probe(con,task,result):
    if result['state']=='complete':
        con.execute("UPDATE jobs SET status='skipped',ended=?,code=0,ppl=?,result_dir=?,message='Effective config and fresh token fingerprints matched; no quantization rerun' WHERE key=?",(now(),result['ppl'],result['result_dir'],task['key']))
        return True
    if result['state']=='incompatible':
        con.execute("UPDATE jobs SET status='failed',ended=?,message=? WHERE key=?",(now(),result.get('reason','incompatible cached result')+'; existing result not overwritten',task['key']))
        return True
    return False

def refresh(db):
    with connect(db) as con:rows=con.execute("SELECT spec,status,worker FROM jobs").fetchall()
    for row in rows:
        if row['status'] in ('running','waiting_gpu') and alive(row['worker']):continue
        task=json.loads(row['spec'])
        try:
            result=probe(task)
        except Exception as error:
            with connect(db) as con:con.execute("UPDATE jobs SET status='failed',ended=?,message=? WHERE key=?",(now(),repr(error),task['key']))
            continue
        with connect(db) as con:
            done=set_probe(con,task,result)
            if not done and row['status'] in ('complete','skipped','interrupted'):
                con.execute("UPDATE jobs SET status='pending',worker=NULL,ppl=NULL,message='No completed result; ready to run' WHERE key=?",(task['key'],))
    return snapshot(db)

def gpu_busy(gpu):
    data=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True)
    lookup={int(line.split(',')[0]):line.split(',')[1].strip() for line in data.splitlines()}
    if gpu not in lookup:raise RuntimeError('GPU index unavailable')
    data=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    return any(line.split(',')[0].strip()==lookup[gpu] for line in data.splitlines())

def worker(db,gpu):
    locks=ROOT/'official_runs';locks.mkdir(exist_ok=True)
    lock=(locks/f'gpu-{gpu}.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (RUNTIME/'worker.pid').write_text(str(os.getpid()))
    child=None;current_key=None
    def stop(signum,frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        if current_key is not None:
            with connect(db) as con:con.execute("UPDATE jobs SET status='interrupted',ended=?,message='Stopped; task can resume on next queue launch' WHERE key=?",(now(),current_key))
            snapshot(db)
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    print(f'{now()} GPU={gpu}, worker={os.getpid()}, checking completed results on CPU',flush=True)
    refresh(db)
    with connect(db) as con:con.execute("UPDATE jobs SET status='pending',worker=NULL WHERE status='interrupted'")
    while True:
        with connect(db) as con:row=con.execute("SELECT spec FROM jobs WHERE status='pending' ORDER BY ordinal LIMIT 1").fetchone()
        if row is None:break
        task=json.loads(row['spec']);current_key=task['key']
        try:result=probe(task)
        except Exception as error:
            with connect(db) as con:con.execute("UPDATE jobs SET status='failed',ended=?,message=? WHERE key=?",(now(),repr(error),task['key']))
            snapshot(db);continue
        with connect(db) as con:done=set_probe(con,task,result)
        if done:snapshot(db);continue
        while gpu_busy(gpu):
            with connect(db) as con:con.execute("UPDATE jobs SET status='waiting_gpu',worker=?,message='GPU2 busy; waiting without starting a quantization process' WHERE key=?",(os.getpid(),task['key']))
            snapshot(db);print(f'{now()} GPU {gpu} busy; waiting 30 seconds',flush=True);time.sleep(30)
        log=RUNTIME/'logs'/(task['key'].replace('/','__')+'.log');log.parent.mkdir(exist_ok=True)
        with connect(db) as con:con.execute("UPDATE jobs SET status='running',worker=?,started=?,ended=NULL,log=?,message=NULL WHERE key=?",(os.getpid(),now(),str(log),task['key']))
        snapshot(db)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
            TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        command=[sys.executable,'-B','-u','-m','experiments.ours.column_mixed',*task['argv']]
        print(f'{now()} START {task["key"]}',flush=True);code=None
        try:
            with log.open('a',buffering=1) as stream:
                stream.write(now()+' '+json.dumps(command)+'\n')
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                code=child.wait();child=None
            result=probe(task) if code==0 else {'state':'error'}
            if code==0 and result['state']=='complete':
                status='complete';message='PPL saved and token fingerprints verified'
            else:status='failed';message='Process exited '+str(code)+' or result verification failed; see log'
        except Exception as error:status='failed';message=repr(error);result={}
        with connect(db) as con:con.execute('UPDATE jobs SET status=?,ended=?,code=?,message=?,result_dir=?,ppl=? WHERE key=?',
            (status,now(),code,message,result.get('result_dir'),result.get('ppl'),task['key']))
        snapshot(db);print(f'{now()} {status.upper()} {task["key"]}: {message}',flush=True)
        current_key=None
    print(json.dumps(snapshot(db)['counts']),flush=True)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,choices=[2],default=2)
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--refresh',action='store_true',help='Verify existing results and fresh tokens on CPU without running experiments')
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--stop',action='store_true')
    parser.add_argument('--probe',choices=[t['key'] for t in tasks()],help=argparse.SUPPRESS)
    args=parser.parse_args(argv)
    if args.plan:print(json.dumps(tasks(),ensure_ascii=False,indent=2));return
    if args.probe:
        task=next(t for t in tasks() if t['key']==args.probe)
        print('RESULT_PROBE '+json.dumps(probe_result(task),ensure_ascii=False),flush=True);return
    db=initialize();reap(db)
    pidfile=RUNTIME/'worker.pid'
    if args.stop:
        if pidfile.exists() and alive(int(pidfile.read_text())):
            os.kill(int(pidfile.read_text()),signal.SIGTERM);print('Stop requested for this queue worker')
        else:print('No active ours queue worker')
        return
    if args.refresh:
        print(json.dumps(refresh(db),ensure_ascii=False,indent=2));return
    if args.status:print(json.dumps(snapshot(db),ensure_ascii=False,indent=2));return
    if pidfile.exists() and alive(int(pidfile.read_text())):
        print('Already running ours queue PID='+pidfile.read_text());return
    if args.retry_failed:
        with connect(db) as con:con.execute("UPDATE jobs SET status='pending',worker=NULL WHERE status='failed'")
    if args.detach:
        with (RUNTIME/'worker.log').open('a') as stream:
            process=subprocess.Popen([sys.executable,'-B','-u','-m','experiments.ours.queue','--gpu',str(args.gpu)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(f'Started ours queue PID={process.pid}, GPU={args.gpu}, log={RUNTIME/"worker.log"}');return
    worker(db,args.gpu)

if __name__=='__main__':main()

