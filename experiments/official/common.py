"""Aligned WikiText/C4 PPL using author repositories. Never saves model tensors."""
import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from utils.data_utils import load_local_text_dataset, sample_token_windows, tokenize_text_stream
from utils.eval_utils import evaluate_ppl
from utils.model_utils import load_model_and_tokenizer, resolve_model_path

ROOT = Path(__file__).resolve().parents[2]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True)
    p.add_argument('--calib-files', nargs='+', required=True)
    p.add_argument('--eval-files', nargs='+', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--cache-dir', default=str(ROOT/'cache'/'datasets'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float16', 'float32'])
    p.add_argument('--attn-implementation', default='sdpa', choices=['sdpa', 'eager'])
    p.add_argument('--n-bit', type=int, default=4, choices=[4])
    p.add_argument('--nsamples', type=int, default=128)
    p.add_argument('--calib-seqlen', type=int, default=2048)
    p.add_argument('--calib-sampling', default='concat', choices=['concat', 'document'])
    p.add_argument('--sampling', default='concat', choices=['concat', 'document'])
    p.add_argument('--eval-nsamples', type=int, default=128)
    p.add_argument('--seqlen', type=int, default=4096)
    p.add_argument('--stride', type=int, default=4096)
    p.add_argument('--text-column', default='text')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cpu-threads', type=int, default=4)
    return p


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def token_hash(ids):
    return hashlib.sha256(ids.cpu().contiguous().numpy().tobytes()).hexdigest()


def run(args, quantize, finalize_model=None):
    if min(args.nsamples, args.eval_nsamples, args.cpu_threads) < 1:
        raise ValueError('Sample/thread counts must be positive')
    if min(args.seqlen, args.calib_seqlen) < 2 or not 1 <= args.stride <= args.seqlen:
        raise ValueError('Invalid context window or stride')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    source = resolve_model_path(args.model)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'metrics.json').exists():
        raise FileExistsError(f'Refusing to overwrite completed run: {output}')
    metadata = {"method": args.method, "implementation": "official_source_with_recorded_compatibility_adapters",
                "arguments": vars(args), "interface_sources": interface_sources(args.method), "source_model": str(source), "model_persisted": False,
                "torch_version": str(torch.__version__), "transformers_version": transformers.__version__}
    write_json(output/'config.json', metadata)
    stage, model = 'loading', None
    try:
        model, tokenizer = load_model_and_tokenizer(str(source), device='cpu', dtype=args.quant_dtype,
            attn_implementation=args.attn_implementation)
        if model.config.model_type not in ('llama', 'qwen2'):
            raise ValueError('These entries support the five selected Llama/Qwen2 models')
        limit = getattr(model.config, 'max_position_embeddings', None)
        if limit is not None and max(args.seqlen, args.calib_seqlen) > limit:
            raise ValueError(f'Context window exceeds model maximum {limit}')
        stage = 'calibration_data'
        dataset = load_local_text_dataset({'calib':args.calib_files}, cache_dir=args.cache_dir,
                                         text_column=args.text_column)['calib']
        sampled = sample_token_windows(dataset, tokenizer, mode=args.calib_sampling, nsamples=args.nsamples,
            seqlen=args.calib_seqlen, seed=args.seed, text_column=args.text_column)
        ids = sampled['input_ids'].cpu().long().contiguous()
        metadata['calibration'] = {"input_shape":list(ids.shape), "input_ids_sha256":token_hash(ids),
                                   "sampling":sampled['metadata'], "augmentation":"none"}
        write_json(output/'config.json', metadata)
        write_json(output/'calibration_data.json', metadata['calibration'])
        print(f'Calibration {list(ids.shape)} SHA256={token_hash(ids)}', flush=True)
        stage = 'official_quantization'
        started = time.perf_counter()
        report = quantize(model, ids, args, ROOT, device)
        report['quantization_seconds'] = time.perf_counter()-started
        write_json(output/'quantization.json', report)
        del ids, dataset
        gc.collect()
        stage = 'evaluation_data'
        dataset = load_local_text_dataset({'eval':args.eval_files}, cache_dir=args.cache_dir,
                                         text_column=args.text_column)['eval']
        if args.sampling == 'concat':
            eval_ids = tokenize_text_stream(dataset, tokenizer, text_column=args.text_column)
        else:
            eval_ids = sample_token_windows(dataset, tokenizer, mode='document', nsamples=args.eval_nsamples,
                seqlen=args.seqlen, seed=args.seed, text_column=args.text_column)['input_ids']
        eval_ids = eval_ids.cpu().long().contiguous()
        if finalize_model is not None:
            finalize_model(model, args.dtype)
        model.to(device).eval()
        model.config.use_cache = False
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        stage = 'evaluation'
        started = time.perf_counter()
        metrics = evaluate_ppl(model, eval_ids, seqlen=args.seqlen, stride=args.stride, drop_last=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        metrics.update({"method": args.method, "implementation": metadata['implementation'],
            "source_model": str(source), "n_bit": args.n_bit, "dtype": args.dtype,
            "input_shape":list(eval_ids.shape), "input_ids_sha256":token_hash(eval_ids),
            "calibration":metadata['calibration'], "eval_files":args.eval_files,
            "sampling":args.sampling, "evaluation_seconds":time.perf_counter()-started,
            "storage":report['storage'], "packed":report['packed'], "model_persisted":False,
            "official_sources":report['official_sources']})
        for key in ('variant', 'actual_sparse_percent', 'actual_packed_bits_per_quantized_linear_weight', 'inference_backend'):
            if key in report:
                metrics[key] = report[key]
        if device.type == 'cuda':
            metrics['gpu_name'] = torch.cuda.get_device_name(device)
            metrics['peak_gpu_allocated_gib'] = torch.cuda.max_memory_allocated(device)/1024**3
        write_json(output/'metrics.json', metrics)
        write_json(output/'summary.json', {"status":"complete", "metrics":metrics, "model_persisted":False})
        print(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        print(f'Completed: {output}/metrics.json', flush=True)
        return metrics
    except BaseException as error:
        write_json(output/'summary.json', {"status":"failed", "stage":stage, "error":repr(error), "model_persisted":False})
        raise
    finally:
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def interface_sources(method):
    paths = [Path(__file__), Path(__file__).parent/'_source.py',
             Path(__file__).parent/method/'run.py', Path(__file__).parent/method/'adapter.py']
    if method == 'squeezellm':
        paths += [Path(__file__).parent/method/name for name in ('cuda_backend.py','build_cuda.py','select_range.py')]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
