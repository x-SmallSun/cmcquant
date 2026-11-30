"""AAAC/CMPQ新接口共用实验流程；不修改已有utils.ptq_experiment方法注册。"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig

from utils.data_utils import load_local_text_dataset, sample_token_windows, tokenize_text_stream
from utils.eval_utils import evaluate_ppl
from utils.model_utils import load_model_and_tokenizer, resolve_model_path
from utils.ptq_experiment import _dtype, write_json
from utils.calibration_augmentation import (add_calibration_augmentation_args,
    validate_calibration_augmentation_args, augment_calibration_from_args)


ROOT=Path(__file__).resolve().parents[2]
PAPERS={'aaac':'https://arxiv.org/html/2605.08692v2','cmpq':'https://arxiv.org/html/2410.13056v4'}


def _hash_ids(value):
    return hashlib.sha256(value.cpu().contiguous().numpy().tobytes()).hexdigest()


def parse_args(method,evaluate,argv=None):
    if method not in PAPERS:raise ValueError('仅支持aaac和cmpq。')
    parser=argparse.ArgumentParser(description=f'{method.upper()}论文参考实现'+('与PPL' if evaluate else '准备'))
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model')
    source.add_argument('--prepared-model',help='读取此前显式保存的浮点模拟量化模型')
    parser.add_argument('--models-root',default=str(ROOT/'models'))
    parser.add_argument('--calib-files',nargs='+')
    parser.add_argument('--eval-files',nargs='+')
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--cache-dir',default=str(ROOT/'cache'/'datasets'))
    parser.add_argument('--text-column',default='text')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--dtype',choices=['auto','float16','bfloat16','float32'],default='auto')
    parser.add_argument('--attn-implementation',choices=['sdpa','eager'],default='sdpa')
    parser.add_argument('--cpu-threads',type=int,default=4)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--nsamples',type=int,default=4 if method=='aaac' else 128)
    parser.add_argument('--calib-seqlen',type=int,default=2048)
    parser.add_argument('--calib-sampling',choices=['concat','document'],default='concat')
    add_calibration_augmentation_args(parser)
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--sampling',choices=['concat','document'],default='concat')
    parser.add_argument('--eval-nsamples',type=int,default=128)
    parser.add_argument('--seqlen',type=int,default=4096)
    parser.add_argument('--stride',type=int,default=None)
    parser.add_argument('--include-tail',action='store_true')
    parser.add_argument('--save-model',action='store_true',help='唯一写入权重开关；默认只保存JSON统计')
    if method=='aaac':
        parser.add_argument('--n-bit',type=int,choices=[4],default=4)
        parser.add_argument('--group-size',type=int,default=128)
        parser.add_argument('--selection-size',type=int,default=16)
        parser.add_argument('--outer-iters',type=int,default=3)
        parser.add_argument('--inner-iters',type=int,default=10)
        parser.add_argument('--row-chunk-size',type=int,default=64)
        parser.add_argument('--scale-dtype',choices=['float16','bfloat16','float32'],default='float16')
    else:
        parser.add_argument('--n-bit','--average-bits',dest='n_bit',type=float,default=3.0,
                            help='CMPQ目标平均通道位宽，支持[2,4]小数')
        parser.add_argument('--max-iters',type=int,default=50)
        parser.add_argument('--tol',type=float,default=1e-5)
        parser.add_argument('--channel-batch-size',type=int,default=64)
        parser.add_argument('--activation-outlier-fraction',type=float,default=.0045)
        parser.add_argument('--quantization-outlier-fraction',type=float,default=.0005)
    args=parser.parse_args(argv)
    validate_calibration_augmentation_args(args)
    if args.prepared_model is None and not args.calib_files:raise ValueError('从原始模型量化必须提供--calib-files。')
    if evaluate and not args.eval_files:raise ValueError('PPL评测必须提供--eval-files。')
    for name in ('cpu_threads','nsamples','batch_size','eval_nsamples'):
        if getattr(args,name)<1:raise ValueError(f'{name}须为正整数。')
    if args.calib_seqlen<2 or args.seqlen<2:raise ValueError('校准与评测窗口至少为2。')
    if args.stride is not None and not 1<=args.stride<=args.seqlen:raise ValueError('stride须在[1,seqlen]内。')
    if method=='aaac':
        from aaac.quantizer import validate_options
        validate_options(args.n_bit,args.group_size,args.selection_size,args.outer_iters,args.inner_iters,args.row_chunk_size,args.scale_dtype)
    else:
        from cmpq.quantizer import validate_options
        validate_options(args.n_bit,args.max_iters,args.tol,args.channel_batch_size,args.activation_outlier_fraction,args.quantization_outlier_fraction)
    return args


def run_experiment(method,prepare_model,*,evaluate=True,argv=None):
    args=parse_args(method,evaluate,argv)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    device=torch.device(args.device)
    if device.type not in ('cpu','cuda'):raise ValueError('仅支持CPU/CUDA。')
    if device.type=='cuda':
        index=0 if device.index is None else device.index
        if not torch.cuda.is_available() or not 0<=index<torch.cuda.device_count():
            raise ValueError('CUDA逻辑编号不可用；设置CUDA_VISIBLE_DEVICES后从cuda:0编号。')
        device=torch.device('cuda',index)
        torch.cuda.set_device(device)
    source=resolve_model_path(args.prepared_model or args.model,args.models_root)
    output=Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    config=AutoConfig.from_pretrained(str(source),local_files_only=True)
    limit=getattr(config,'max_position_embeddings',None)
    if evaluate and isinstance(limit,int) and args.seqlen>limit:
        result={'status':'skipped_context_limit','method':method,'source_model':str(source),
                'seqlen':args.seqlen,'context_limit':limit}
        write_json(output/'summary.json',result)
        print(f'跳过：评测窗口{args.seqlen}超过模型上限{limit}。',flush=True)
        return result
    if args.prepared_model is None and isinstance(limit,int) and args.calib_seqlen>limit:
        raise ValueError('校准窗口超过模型上下文上限。')
    dtype=_dtype(config,args.dtype)
    metadata={'method':method,'implementation':'paper_reference','paper_url':PAPERS[method],
        'arguments':vars(args),'model_loaded_from':str(source),'resolved_dtype':dtype,
        'torch_version':str(torch.__version__),'transformers_version':transformers.__version__}
    write_json(output/'config.json',metadata)
    model=None
    stage='loading'
    try:
        print(f'加载模型到CPU：{source}，dtype={dtype}',flush=True)
        model,tokenizer=load_model_and_tokenizer(str(source),device='cpu',dtype=dtype,
                                               attn_implementation=args.attn_implementation)
        if args.prepared_model:
            saved=json.loads((source/'ptq_metadata.json').read_text(encoding='utf-8'))
            if saved['method']!=method:raise ValueError('保存模型的方法与当前入口不匹配。')
            quantization=saved['quantization']
        else:
            stage='calibration_data'
            dataset=load_local_text_dataset({'calib':args.calib_files},cache_dir=args.cache_dir,text_column=args.text_column)['calib']
            sampled=sample_token_windows(dataset,tokenizer,mode=args.calib_sampling,nsamples=args.nsamples,
                seqlen=args.calib_seqlen,seed=args.seed,text_column=args.text_column)
            ids=sampled['input_ids'].cpu().long().contiguous()
            ids,augmentation=augment_calibration_from_args(model,tokenizer,ids,args,source_model=source,device=device)
            metadata['calibration']={'input_shape':list(ids.shape),'input_ids_sha256':_hash_ids(ids),
                                     'sampling':sampled['metadata'],'augmentation':augmentation}
            write_json(output/'calibration_data.json',augmentation)
            write_json(output/'config.json',metadata)
            stage='quantization'
            model,quantization=prepare_model(model,ids,args,str(device))
            quantization['calibration_data']=augmentation
            del ids
        write_json(output/'quantization.json',quantization)
        model.to(device='cpu')
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
        saved_model=None
        if args.save_model:
            stage='saving_model'
            saved_model=output/'model'
            if saved_model.exists() and any(saved_model.iterdir()):raise FileExistsError('模型保存目录已非空，请使用新的output-dir。')
            model.save_pretrained(str(saved_model),safe_serialization=True,max_shard_size='5GB')
            tokenizer.save_pretrained(str(saved_model))
            write_json(saved_model/'ptq_metadata.json',{'method':method,'implementation':'paper_reference','quantization':quantization})
        if not evaluate:
            result={'status':'prepared','method':method,'implementation':'paper_reference',
                'quantized_linear_layers':quantization['quantized_linear_layers'],
                'model_persisted':saved_model is not None,'saved_model':str(saved_model) if saved_model else None}
            write_json(output/'summary.json',result)
            print('准备完成。'+('已显式保存模型。' if saved_model else '仅保存JSON；run会在内存重新量化。'),flush=True)
            return result
        stage='evaluation'
        dataset=load_local_text_dataset({'eval':args.eval_files},cache_dir=args.cache_dir,text_column=args.text_column)['eval']
        if args.sampling=='concat':ids=tokenize_text_stream(dataset,tokenizer,text_column=args.text_column)
        else:ids=sample_token_windows(dataset,tokenizer,mode='document',nsamples=args.eval_nsamples,
            seqlen=args.seqlen,seed=args.seed,text_column=args.text_column)['input_ids']
        ids=ids.cpu().long().contiguous()
        model.to(device=device)
        model.eval()
        model.config.use_cache=False
        if device.type=='cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter()
        metrics=evaluate_ppl(model,ids,seqlen=args.seqlen,stride=args.stride,drop_last=not args.include_tail)
        if device.type=='cuda':torch.cuda.synchronize(device)
        metrics.update({'method':method,'implementation':'paper_reference','paper_url':PAPERS[method],
            'n_bit':quantization['n_bit'],'source_model':str(source),'device':str(device),
            'evaluation_seconds':time.perf_counter()-started,'input_shape':list(ids.shape),'input_ids_sha256':_hash_ids(ids),
            'eval_files':args.eval_files,'sampling':args.sampling,'calibration_data':quantization.get('calibration_data'),
            'quantized_linear_layers':quantization['quantized_linear_layers'],'actual_parameter_dtype':str(next(model.parameters()).dtype),
            'parameter_count':sum(p.numel() for p in model.parameters()),
            'parameter_tensor_gib':sum(p.numel()*p.element_size() for p in model.parameters())/1024**3,
            'storage':'dequantized_float','packed':False,'model_persisted':saved_model is not None,
            'torch_version':str(torch.__version__),'transformers_version':transformers.__version__})
        if method=='cmpq':
            for key in ('average_regular_weight_bits','actual_outlier_fraction','regular_plus_outlier_value_bpw'):
                metrics[key]=quantization.get(key)
        if device.type=='cuda':
            metrics['gpu_name']=torch.cuda.get_device_name(device)
            metrics['peak_gpu_allocated_gib']=torch.cuda.max_memory_allocated(device)/1024**3
        write_json(output/'metrics.json',metrics)
        write_json(output/'summary.json',{'status':'complete','method':method,'implementation':'paper_reference',
            'ppl':metrics['ppl'],'seqlen':args.seqlen,'metrics_file':str(output/'metrics.json'),
            'model_persisted':saved_model is not None,'saved_model':str(saved_model) if saved_model else None})
        print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)
        return metrics
    except Exception as error:
        write_json(output/'summary.json',{'status':'failed','method':method,'stage':stage,'error':str(error)})
        raise
    finally:
        if model is not None:del model
        gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
