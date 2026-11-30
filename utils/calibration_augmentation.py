"""用未量化模型续写训练集前缀，将新增窗口与原始校准窗口合并。

默认关闭；仅缓存显式指定的生成token，不保存模型，不读取评测数据。
"""

import hashlib
import json
import math
import os
import tempfile
from numbers import Integral
from pathlib import Path

import torch
import transformers
from transformers import GenerationConfig


FORMAT = "cmcquant.calibration_continuation.v1"


def add_calibration_augmentation_args(parser):
    parser.add_argument("--calib-augment", choices=["none", "self_generate"], default="none",
                        help="self_generate用原始模型续写训练集前缀，并与原始校准窗口合并")
    parser.add_argument("--calib-generated-nsamples", type=int, default=None,
                        help="新增窗口数；启用续写时默认等于nsamples，不替换原始窗口")
    parser.add_argument("--calib-prefix-tokens", type=int, default=None,
                        help="每个续写窗口的原始前缀长度；默认calib-seqlen的一半")
    parser.add_argument("--calib-generation-batch-size", type=int, default=1)
    parser.add_argument("--calib-generation-do-sample", action="store_true",
                        help="启用随机采样；默认使用贪心续写")
    parser.add_argument("--calib-generation-temperature", type=float, default=1.0)
    parser.add_argument("--calib-generation-top-p", type=float, default=1.0)
    parser.add_argument("--calib-generation-seed", type=int, default=None,
                        help="生成随机种子；默认沿用seed，不改变后续量化的随机数状态")
    parser.add_argument("--calib-augment-cache", default=None,
                        help="可选生成token缓存文件；存在时严格校验并复用，不存在时生成后保存")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name}应为正整数。")
    return int(value)


def _validate_options(mode, length, count, prefix, batch_size, do_sample, temperature, top_p):
    if mode not in ("none", "self_generate"):
        raise ValueError("calib-augment应为none或self_generate。")
    length = _positive(length, "calib-seqlen")
    count = None if count is None else _positive(count, "calib-generated-nsamples")
    batch_size = _positive(batch_size, "calib-generation-batch-size")
    prefix = length//2 if prefix is None else _positive(prefix, "calib-prefix-tokens")
    if not 1 <= prefix < length:
        raise ValueError("calib-prefix-tokens应大于0且小于calib-seqlen。")
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("生成temperature应为正有限数，top-p应在(0,1]内。")
    if not do_sample and (temperature != 1.0 or top_p != 1.0):
        raise ValueError("设置temperature/top-p时请同时启用--calib-generation-do-sample。")
    return count, prefix, batch_size


def validate_calibration_augmentation_args(args):
    _validate_options(args.calib_augment, args.calib_seqlen, args.calib_generated_nsamples,
                      args.calib_prefix_tokens, args.calib_generation_batch_size,
                      args.calib_generation_do_sample, args.calib_generation_temperature,
                      args.calib_generation_top_p)
    if args.calib_augment == "none" and any((args.calib_generated_nsamples is not None,
            args.calib_prefix_tokens is not None, args.calib_augment_cache is not None,
            args.calib_generation_do_sample, args.calib_generation_seed is not None)):
        raise ValueError("生成参数需要同时指定--calib-augment self_generate。")
    if getattr(args, "prepared_model", None) is not None and args.calib_augment != "none":
        raise ValueError("续写校准数据须从原始--model开始，不能使用--prepared-model。")


def _hash_ids(ids):
    return hashlib.sha256(ids.detach().cpu().long().contiguous().numpy().tobytes()).hexdigest()


def _checkpoint_files(source):
    root = Path(source).expanduser()
    if not root.is_dir():
        return []
    files = set(root.glob("*.safetensors")) | set(root.glob("pytorch_model*.bin"))
    return [{"name": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in sorted(files)]


def augment_calibration_ids(model, original_ids, *, tokenizer=None, source_model,
        device="cuda:0", mode="none", generated_nsamples=None, prefix_tokens=None,
        generation_batch_size=1, do_sample=False, temperature=1.0, top_p=1.0,
        seed=0, cache_file=None, show_progress=True):
    """返回CPU int64合并窗口及JSON元数据。评分和校准应复用同一个返回Tensor。

    新增第t个窗口取原始第(t % N)个窗口的前P个token，再续写L-P个token。
    保留原始N个完整窗口，返回[N+M,L]；不decode再tokenize。
    首次生成时将完整原始模型移至device，结束/失败时恢复原设备和train/eval状态。
    """
    if (not isinstance(original_ids, torch.Tensor) or original_ids.ndim != 2
            or min(original_ids.shape) < 1 or original_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("original_ids应为非空[N,L]整数Tensor。")
    count, prefix, batch_size = _validate_options(mode, original_ids.shape[1], generated_nsamples,
        prefix_tokens, generation_batch_size, do_sample, temperature, top_p)
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("生成seed应为整数。")
    original = original_ids.detach().to(device="cpu", dtype=torch.long, copy=True).contiguous()
    original_hash = _hash_ids(original)
    if mode == "none":
        if cache_file is not None:
            raise ValueError("生成token缓存需要启用self_generate。")
        return original, {"method": "none", "original_shape": list(original.shape),
            "generated_shape": [0, original.shape[1]], "combined_shape": list(original.shape),
            "combined_input_ids_sha256": original_hash, "cache_status": "disabled"}
    count = original.shape[0] if count is None else count
    length = original.shape[1]
    config = model.config
    limit = getattr(config, "max_position_embeddings", None)
    if isinstance(limit, int) and length > limit:
        raise ValueError("续写后的校准窗口超过模型上下文上限。")
    embedding = model.get_input_embeddings()
    vocab_size = embedding.num_embeddings
    if original.min().item() < 0 or original.max().item() >= vocab_size:
        raise ValueError("校准token超出模型词表。")
    parameters = list(model.parameters())
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1 or any(d.type == "meta" for d in devices):
        raise ValueError("续写接口需要位于单一真实设备的模型，暂不处理device_map/meta/offload。")
    original_device = next(iter(devices))
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("续写仅支持CPU/CUDA。")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    source = str(Path(source_model).expanduser().resolve())
    pad_id = getattr(tokenizer, "pad_token_id", None) if tokenizer is not None else None
    if pad_id is None:
        pad_id = getattr(config, "pad_token_id", None)
    if pad_id is None:
        eos = getattr(config, "eos_token_id", None)
        pad_id = eos[0] if isinstance(eos, (list, tuple)) and eos else eos
    if pad_id is None:
        pad_id = 0
    if not isinstance(pad_id, int) or not 0 <= pad_id < vocab_size:
        raise ValueError("生成pad_token_id超出模型词表。")
    context = {"format": FORMAT, "source_model": source, "checkpoint_files": _checkpoint_files(source),
        "model_config_sha256": hashlib.sha256(config.to_json_string().encode()).hexdigest(),
        "model_dtype": str(parameters[0].dtype), "tokenizer_source": str(getattr(tokenizer, "name_or_path", "")),
        "attn_implementation": getattr(config, "_attn_implementation", None),
        "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
        "original_shape": list(original.shape), "original_input_ids_sha256": original_hash,
        "generated_nsamples": count, "prefix_tokens": prefix, "new_tokens": length-prefix,
        "generation_batch_size": batch_size, "do_sample": bool(do_sample),
        "temperature": float(temperature), "top_p": float(top_p), "seed": int(seed),
        "pad_token_id": pad_id, "prefix_selection": "original_index_modulo_N"}
    cache = None if cache_file is None else Path(cache_file).expanduser().resolve()
    if cache is not None and cache.exists():
        payload = torch.load(cache, map_location="cpu", weights_only=True)
        if payload.get("context") != context:
            raise ValueError(f"生成校准缓存与模型、原始token或生成配置不一致，请使用新的缓存路径：{cache}")
        generated = payload.get("generated_ids")
        if (not isinstance(generated, torch.Tensor) or generated.dtype != torch.long
                or tuple(generated.shape) != (count,length)
                or _hash_ids(generated) != payload.get("generated_input_ids_sha256")):
            raise ValueError("生成校准缓存的token形状、类型或校验值不正确。")
        cache_status = "hit"
    else:
        training = model.training
        generated_batches = []
        cuda_devices = [device.index] if device.type == "cuda" else []
        try:
            model.to(device=device)
            model.eval()
            with torch.random.fork_rng(devices=cuda_devices):
                torch.random.default_generator.manual_seed(int(seed))
                if device.type == "cuda":
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(int(seed))
                generation_config = GenerationConfig.from_model_config(config)
                for start in range(0,count,batch_size):
                    stop = min(start+batch_size,count)
                    indices = torch.arange(start,stop,dtype=torch.long)%original.shape[0]
                    inputs = original.index_select(0,indices)[:, :prefix].to(device=device)
                    options = {"max_new_tokens": length-prefix, "min_new_tokens": length-prefix,
                        "do_sample": bool(do_sample), "num_beams": 1, "num_return_sequences": 1,
                        "pad_token_id": pad_id, "use_cache": True,
                        "return_dict_in_generate": False, "output_scores": False}
                    if do_sample:
                        options.update(temperature=float(temperature), top_p=float(top_p), top_k=0)
                    with torch.inference_mode():
                        result = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                                generation_config=generation_config, **options)
                    if tuple(result.shape) != (stop-start,length):
                        raise ValueError("模型续写未达到指定窗口长度；不使用padding凑数。")
                    generated_batches.append(result.detach().to(device="cpu").clone())
                    del inputs,result
                    if show_progress:
                        print(f"生成校准窗口 [{stop}/{count}]：前缀{prefix}+续写{length-prefix}",flush=True)
        finally:
            model.to(device=original_device)
            model.train(training)
        generated = torch.cat(generated_batches,dim=0).long().contiguous()
        cache_status = "generated" if cache is None else "generated_and_saved"
    expected_prefix = original.index_select(0,torch.arange(count)%original.shape[0])[:, :prefix]
    if (generated.min().item() < 0 or generated.max().item() >= vocab_size
            or not torch.equal(generated[:, :prefix], expected_prefix)):
        raise ValueError("生成token的词表范围或保留前缀不正确。")
    if cache is not None and cache_status == "generated_and_saved":
        cache.parent.mkdir(parents=True,exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=cache.parent, prefix=cache.name+".", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                torch.save({"context": context, "generated_ids": generated,
                            "generated_input_ids_sha256": _hash_ids(generated)},stream)
            os.replace(temporary,cache)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    combined = torch.cat((original,generated),dim=0).contiguous()
    return combined, {"method": "self_generate", "original_shape": list(original.shape),
        "generated_shape": list(generated.shape), "combined_shape": list(combined.shape),
        "original_input_ids_sha256": original_hash, "generated_input_ids_sha256": _hash_ids(generated),
        "combined_input_ids_sha256": _hash_ids(combined), "cache_status": cache_status,
        "cache_file": None if cache is None else str(cache), "generation": context}


def augment_calibration_from_args(model, tokenizer, calibration_ids, args, *, source_model, device):
    return augment_calibration_ids(model, calibration_ids, tokenizer=tokenizer, source_model=source_model,
        device=device, mode=args.calib_augment, generated_nsamples=args.calib_generated_nsamples,
        prefix_tokens=args.calib_prefix_tokens, generation_batch_size=args.calib_generation_batch_size,
        do_sample=args.calib_generation_do_sample, temperature=args.calib_generation_temperature,
        top_p=args.calib_generation_top_p, seed=args.seed if args.calib_generation_seed is None else args.calib_generation_seed,
        cache_file=args.calib_augment_cache)
