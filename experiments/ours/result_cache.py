"""Reuse completed column-mixed results by effective configuration and token hashes."""
import fcntl
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
IGNORED={'model','models_root','output_dir','cache_dir','device','cpu_threads','rerun'}

def normalized(arguments,source,dtype):
    values={k:v for k,v in arguments.items() if k not in IGNORED}
    values['source_model']=str(Path(source).expanduser().resolve())
    values['dtype']=str(dtype).removeprefix('torch.')
    values['score_seed']=values.get('seed',0) if values.get('score_seed') is None else values['score_seed']
    values['stride']=values.get('stride') or values.get('seqlen')
    if values.get('codebook_init_weighting') is None:
        values['codebook_init_weighting']=values.get('codebook_weighting')
    return values

def source_hashes():
    paths=list((ROOT/'ours').glob('*.py'))+list((ROOT/'quantization').glob('*.py'))
    paths += [ROOT/'utils'/name for name in ('data_utils.py','eval_utils.py','model_utils.py',
               'calibration_augmentation.py','block_utils.py')]
    paths += [ROOT/'experiments/ours/column_mixed.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}

def signature(args,source,dtype):
    return hashlib.sha256(json.dumps(normalized(vars(args),source,dtype),sort_keys=True).encode()).hexdigest()

def acquire_lock(args,source,dtype):
    folder=ROOT/'cache/result_locks/ours';folder.mkdir(parents=True,exist_ok=True)
    handle=(folder/(signature(args,source,dtype)+'.lock')).open('a+')
    try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError('同一有效配置已有实验正在运行；本次没有启动重复任务。')
    return handle

def protect_output(output,args,source,dtype):
    path=Path(output)/'config.json'
    if path.exists():
        config=json.loads(path.read_text())
        previous_dtype=config.get('resolved_dtype')
        if previous_dtype is None:
            previous_dtype=config['arguments'].get('dtype')
        if previous_dtype in (None,'auto') or normalized(config['arguments'],config['source_model'],previous_dtype)!=normalized(vars(args),source,dtype):
            raise FileExistsError(f'输出目录已有不同配置，拒绝覆盖：{output}')

def check_result(folder,args,source,dtype,calib_hash,eval_hash,current_sources,versions):
    folder=Path(folder)
    try:
        config=json.loads((folder/'config.json').read_text())
        metrics=json.loads((folder/'metrics.json').read_text())
        summary=json.loads((folder/'summary.json').read_text())
        if summary.get('status')!='complete': return None,'not complete'
        if config.get('method')!='column_mixed_codebook_learnable_clipping': return None,'different method'
        old_dtype=config.get('resolved_dtype')
        if not old_dtype or normalized(config['arguments'],config['source_model'],old_dtype)!=normalized(vars(args),source,dtype): return None,'different effective configuration'
        for key,value in versions.items():
            if config.get(key)!=value: return None,'different '+key
        if config['calibration']['input_ids_sha256']!=calib_hash: return None,'different calibration tokens'
        if config['evaluation']['input_ids_sha256']!=eval_hash: return None,'different evaluation tokens'
        if metrics['evaluation']['input_ids_sha256']!=eval_hash: return None,'inconsistent evaluation metadata'
        if not (math.isfinite(metrics['ppl']) and metrics['ppl']>0) or metrics.get('partial') is not False: return None,'invalid or partial PPL'
        if metrics['ppl']!=summary['ppl']: return None,'summary PPL mismatch'
        if metrics['seqlen']!=args.seqlen or metrics['stride']!=(args.stride or args.seqlen) or metrics['drop_last']!=(not args.include_tail): return None,'different evaluation windows'
        if metrics.get('num_predicted_tokens',0)<=0: return None,'no predicted tokens'
        if metrics.get('packed')!=(args.inference_format=='packed'): return None,'different inference storage'
        if args.save_model and (not metrics.get('model_persisted') or not (folder/'model').is_dir()): return None,'requested model is missing'
        recorded=config.get('algorithm_sources')
        review=folder/'result_reuse.json'
        if recorded is not None and recorded!=current_sources: return None,'algorithm source fingerprints changed'
        if recorded is None and review.exists():
            marker=json.loads(review.read_text())
            if marker['reviewed_algorithm_sources']!=current_sources: return None,'sources changed since legacy-result review'
        # Historical runs did not record source hashes. Record the review snapshot,
        # explicitly without claiming those were their original generation sources.
        return metrics,'compatible completed result'
    except (OSError,KeyError,ValueError,TypeError) as error:
        return None,str(error)

def record_legacy_review(folder,current_sources):
    folder=Path(folder);config=json.loads((folder/'config.json').read_text())
    if 'algorithm_sources' not in config and not (folder/'result_reuse.json').exists():
        (folder/'result_reuse.json').write_text(json.dumps({
            'reviewed_algorithm_sources':current_sources,
            'original_generation_sources':'not recorded by historical run',
            'basis':'effective arguments, resolved dtype, software versions and fresh calibration/evaluation token fingerprints'},indent=2))

def find_completed(args,source,dtype,calib_hash,eval_hash,current_sources,versions):
    if args.score_only or getattr(args,'rerun',False): return None
    requested=Path(args.output_dir).expanduser().resolve()
    folders={requested}
    roots=[requested.parent]
    for dataset in ('wikitext','c4','results','result'):
        roots.append(ROOT/dataset/'ours/column_mixed'/Path(source).name)
    for root in roots:
        if root.is_dir(): folders.update(p.parent.resolve() for p in root.rglob('metrics.json'))
    def priority(path):
        stamp=(path/'metrics.json').stat().st_mtime_ns if (path/'metrics.json').exists() else 0
        return (path!=requested,-stamp,str(path))
    for folder in sorted(folders,key=priority):
        metrics,_=check_result(folder,args,source,dtype,calib_hash,eval_hash,current_sources,versions)
        if metrics is not None:
            record_legacy_review(folder,current_sources)
            return folder,metrics
    return None

