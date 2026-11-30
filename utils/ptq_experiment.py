"""GPTQ、SqueezeLLM、OmniQuant 共用的数据、配置保存和 PPL 实验流程。"""

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig

from utils.data_utils import load_local_text_dataset, sample_token_windows, tokenize_text_stream
from utils.eval_utils import evaluate_ppl
from utils.model_utils import load_model_and_tokenizer, resolve_model_path
from utils.calibration_augmentation import (add_calibration_augmentation_args,
    validate_calibration_augmentation_args, augment_calibration_from_args)


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _hash_tokens(ids):
    return hashlib.sha256(ids.cpu().contiguous().numpy().tobytes()).hexdigest()


def _parser(method, evaluate):
    if method not in ("gptq", "squeezellm", "omniquant"):
        raise ValueError(f"未知量化方法：{method}")
    parser = argparse.ArgumentParser(description=f"{method} 模拟量化" + ("与 PPL" if evaluate else "准备"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--prepared-model", default=None, help="可选：读取显式保存过的量化模型")
    parser.add_argument("--models-root", default=str(ROOT / "models"))
    parser.add_argument("--calib-files", nargs="+", default=None)
    parser.add_argument("--eval-files", nargs="+", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cache-dir", default=str(ROOT / "cache" / "datasets"))
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-bit", type=int, default=4)
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--calib-seqlen", type=int, default=2048)
    parser.add_argument("--calib-sampling", choices=["concat", "document"], default="concat")
    add_calibration_augmentation_args(parser)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sampling", choices=["concat", "document"], default="concat")
    parser.add_argument("--eval-nsamples", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--include-tail", action="store_true")
    parser.add_argument("--save-model", action="store_true", help="显式启用才保存浮点模拟量化模型")
    if method == "gptq":
        parser.add_argument("--group-size", type=int, default=128)
        parser.add_argument("--block-size", type=int, default=128)
        parser.add_argument("--damp", type=float, default=0.01)
        parser.add_argument("--act-order", action="store_true")
        parser.add_argument("--symmetric", action="store_true")
        parser.add_argument("--no-true-sequential", dest="true_sequential", action="store_false")
        parser.set_defaults(true_sequential=True)
    elif method == "squeezellm":
        parser.add_argument("--max-iters", type=int, default=50)
        parser.add_argument("--kmeans-workers", type=int, default=4)
        parser.add_argument("--sensitivity-percent", type=float, default=0.0)
        parser.add_argument("--outlier-range", type=float, default=None)
        parser.add_argument("--sparse-percent", type=float, default=None,
                            help="自动选择全模型IQR倍数，约束敏感值与幅值离群值的并集百分比，例如0.45")
        parser.add_argument("--target-avg-bits", type=float, default=None,
                            help="按量化Linear的索引、FP32码本及int32 CSR格式估算平均bit预算，与sparse-percent/outlier-range互斥")
        parser.add_argument("--sparse-search-iters", type=int, default=32)
        parser.add_argument("--fisher-loss-scale", type=float, default=None)
    else:
        parser.add_argument("--group-size", type=int, default=-1,
                            help="-1 为论文默认的逐输出行；128 为 g128 配置")
        parser.add_argument("--epochs", type=int, default=None,
                            help="默认 W2A16 为40，其余为20")
        parser.add_argument("--lwc-lr", type=float, default=1e-2,
                            help="官方代码默认1e-2；论文文字5e-3可显式指定")
        parser.add_argument("--weight-decay", type=float, default=0.0)
        parser.add_argument("--max-grad-norm", type=float, default=None)
        parser.add_argument("--symmetric", action="store_true")
        parser.add_argument("--disable-zero-point", action="store_true")
        parser.add_argument("--select-best", action="store_true",
                            help="项目扩展；默认使用最后一轮参数，与官方训练流程一致")
    return parser


def _validate(args, method, evaluate):
    validate_calibration_augmentation_args(args)
    if (args.model is None) == (args.prepared_model is None):
        raise ValueError("请在 --model 与 --prepared-model 中选择一个。")
    if args.prepared_model is None and not args.calib_files:
        raise ValueError("从原始模型量化时必须指定 --calib-files。")
    if evaluate and not args.eval_files:
        raise ValueError("PPL 评测必须指定 --eval-files。")
    for name in ("cpu_threads", "nsamples", "batch_size", "eval_nsamples"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} 必须为正整数。")
    if args.seqlen < 2 or args.calib_seqlen < 2:
        raise ValueError("校准与评测窗口长度至少为 2。")
    if args.stride is not None and not 1 <= args.stride <= args.seqlen:
        raise ValueError("stride 必须在 [1,seqlen] 内。")
    if method == "gptq":
        if (not 1 <= args.n_bit <= 8 or (args.group_size != -1 and args.group_size < 1)
                or args.block_size < 1 or not math.isfinite(args.damp) or args.damp < 0):
            raise ValueError("GPTQ 位宽、分组、块大小或 damping 参数无效。")
    elif method == "squeezellm":
        from squeezellm.sparsity import validate_sparse_options
        validate_sparse_options(args.sensitivity_percent, args.outlier_range, args.sparse_percent,
                                args.target_avg_bits, args.sparse_search_iters)
        if args.n_bit not in (3, 4) or args.max_iters < 1 or args.kmeans_workers < 1:
            raise ValueError("SqueezeLLM 支持 3/4 bit；聚类迭代数和 worker 数须为正。")
        if not math.isfinite(args.sensitivity_percent) or not 0 <= args.sensitivity_percent < 100:
            raise ValueError("sensitivity-percent 的单位是百分数，范围应为 [0,100)。")
        if args.outlier_range is not None and (not math.isfinite(args.outlier_range) or args.outlier_range <= 0):
            raise ValueError("outlier-range 应为正有限数。")
        if args.fisher_loss_scale is not None and (not math.isfinite(args.fisher_loss_scale) or args.fisher_loss_scale <= 0):
            raise ValueError("fisher-loss-scale 应为正有限数。")
        if args.batch_size != 1:
            raise ValueError("SqueezeLLM 的 Fisher 必须逐样本计算，请保持 batch-size=1。")
    else:
        if args.epochs is None:
            args.epochs = 40 if args.n_bit == 2 else 20
        if not 2 <= args.n_bit <= 8 or args.epochs < 0:
            raise ValueError("OmniQuant 位宽应为2~8，epochs不能为负。")
        if args.group_size != -1 and args.group_size < 1:
            raise ValueError("group-size 应为正整数或 -1。")
        if (not math.isfinite(args.lwc_lr) or args.lwc_lr <= 0
                or not math.isfinite(args.weight_decay) or args.weight_decay < 0):
            raise ValueError("lwc-lr 应为正有限数，weight-decay 应为非负有限数。")
        if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
            raise ValueError("max-grad-norm 应为正有限数。")
        if args.disable_zero_point and not args.symmetric:
            raise ValueError("关闭零点时请同时启用 symmetric。")


def _dtype(config, requested):
    if requested != "auto":
        return requested
    value = getattr(config, "dtype", None)
    if value is None:
        value = getattr(config, "torch_dtype", None)
    name = str(value or torch.float32).removeprefix("torch.")
    if name not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"暂不支持 dtype={name}")
    return name


def run_experiment(method, prepare_model, *, evaluate=True, argv=None):
    """
    run 默认在内存完成 prepare+PPL；prepare 单独运行时只保存准备统计。
    --save-model 是唯一写入模型权重的开关；保存后可用 --prepared-model 单独评测。
    """
    args = _parser(method, evaluate).parse_args(argv)
    _validate(args, method, evaluate)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("仅支持 CPU/CUDA。")
    if device.type == "cuda":
        index = 0 if device.index is None else device.index
        if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
            raise ValueError("CUDA 编号不可用；CUDA_VISIBLE_DEVICES 后请使用可见设备的逻辑编号。")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    source = resolve_model_path(args.prepared_model or args.model, args.models_root)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = AutoConfig.from_pretrained(str(source), local_files_only=True)
    limit = getattr(config, "max_position_embeddings", None)
    if evaluate and isinstance(limit, int) and args.seqlen > limit:
        result = {"status": "skipped_context_limit", "method": method,
                  "source_model": str(source), "seqlen": args.seqlen, "context_limit": limit}
        write_json(output/"summary.json", result)
        print(f"跳过 {source.name}：PPL 窗口 {args.seqlen} 超过模型上限 {limit}。", flush=True)
        return result
    if args.prepared_model is None and isinstance(limit, int) and args.calib_seqlen > limit:
        raise ValueError("校准窗口超过模型上下文上限。")
    dtype = _dtype(config, args.dtype)
    metadata = {"method": method, "arguments": vars(args), "model_loaded_from": str(source),
                "resolved_dtype": dtype, "torch_version": str(torch.__version__),
                "transformers_version": transformers.__version__}
    write_json(output/"config.json", metadata)
    stage, model = "loading", None
    try:
        print(f"加载模型到 CPU：{source}，dtype={dtype}", flush=True)
        model, tokenizer = load_model_and_tokenizer(str(source), device="cpu", dtype=dtype,
                                                    attn_implementation=args.attn_implementation)
        if args.prepared_model is not None:
            saved = json.loads((source/"ptq_metadata.json").read_text(encoding="utf-8"))
            if saved["method"] != method:
                raise ValueError("读取的量化模型方法与当前入口不匹配。")
            quantization = saved["quantization"]
        else:
            stage = "quantization"
            dataset = load_local_text_dataset({"calib": args.calib_files}, cache_dir=args.cache_dir,
                                             text_column=args.text_column)["calib"]
            sampled = sample_token_windows(dataset, tokenizer, mode=args.calib_sampling,
                                           nsamples=args.nsamples, seqlen=args.calib_seqlen,
                                           seed=args.seed, text_column=args.text_column)
            calibration_ids = sampled["input_ids"].cpu().long().contiguous()
            stage = "calibration_data"
            calibration_ids, augmentation = augment_calibration_from_args(
                model, tokenizer, calibration_ids, args, source_model=source, device=device)
            write_json(output/"calibration_data.json", augmentation)
            metadata["calibration"] = {"input_shape": list(calibration_ids.shape),
                                       "input_ids_sha256": _hash_tokens(calibration_ids),
                                       "sampling": sampled["metadata"], "augmentation": augmentation}
            write_json(output/"config.json", metadata)
            stage = "quantization"
            model, quantization = prepare_model(model, calibration_ids, args, str(device))
            quantization["calibration_data"] = augmentation
            del calibration_ids
        write_json(output/"quantization.json", quantization)
        model.to(device="cpu")
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        saved_model = None
        if args.save_model:
            stage = "saving_model"
            saved_model = output/"model"
            model.save_pretrained(str(saved_model), safe_serialization=True, max_shard_size="5GB")
            tokenizer.save_pretrained(str(saved_model))
            write_json(saved_model/"ptq_metadata.json", {"method": method, "quantization": quantization})

        if not evaluate:
            result = {"status": "prepared", "method": method,
                      "quantized_linear_layers": quantization["quantized_linear_layers"],
                      "saved_model": str(saved_model) if saved_model else None,
                      "model_persisted": saved_model is not None}
            write_json(output/"summary.json", result)
            print("准备完成。" + (f"模型保存在 {saved_model}" if saved_model else
                  "仅保存统计；后续 run 默认在内存重新准备后直接测量。"), flush=True)
            return result

        stage = "evaluation"
        dataset = load_local_text_dataset({"eval": args.eval_files}, cache_dir=args.cache_dir,
                                         text_column=args.text_column)["eval"]
        if args.sampling == "concat":
            eval_ids = tokenize_text_stream(dataset, tokenizer, text_column=args.text_column)
        else:
            eval_ids = sample_token_windows(dataset, tokenizer, mode="document",
                                           nsamples=args.eval_nsamples, seqlen=args.seqlen,
                                           seed=args.seed, text_column=args.text_column)["input_ids"]
        eval_ids = eval_ids.cpu().long().contiguous()
        model.to(device=device)
        model.eval()
        model.config.use_cache = False
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        metrics = evaluate_ppl(model, eval_ids, seqlen=args.seqlen, stride=args.stride,
                               drop_last=not args.include_tail)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        metrics.update({"method": method, "variant": quantization.get("variant"),
                        "n_bit": quantization["n_bit"], "source_model": str(source),
                        "actual_parameter_dtype": str(next(model.parameters()).dtype),
                        "device": str(device), "evaluation_seconds": time.perf_counter()-started,
                        "parameter_count": sum(p.numel() for p in model.parameters()),
                        "parameter_tensor_gib": sum(p.numel()*p.element_size() for p in model.parameters())/1024**3,
                        "input_shape": list(eval_ids.shape), "input_ids_sha256": _hash_tokens(eval_ids),
                        "eval_files": args.eval_files, "sampling": args.sampling,
                        "quantized_linear_layers": quantization["quantized_linear_layers"],
                        "calibration_data": quantization.get("calibration_data"),
                        "storage": "dequantized_float", "packed": False,
                        "torch_version": str(torch.__version__), "transformers_version": transformers.__version__})
        if device.type == "cuda":
            metrics["gpu_name"] = torch.cuda.get_device_name(device)
            metrics["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(device)/1024**3
        if method == "squeezellm":
            for key in ("actual_sparse_percent", "num_sparse_weights", "estimated_bits_per_quantized_weight",
                        "estimated_quantized_linear_storage_bits", "storage_estimate_only"):
                metrics[key] = quantization.get(key)
        write_json(output/"metrics.json", metrics)
        write_json(output/"summary.json", {"status": "complete", "method": method,
                   "ppl": metrics["ppl"], "seqlen": args.seqlen,
                   "metrics_file": str(output/"metrics.json"),
                   "saved_model": str(saved_model) if saved_model else None})
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        return metrics
    except Exception as error:
        write_json(output/"summary.json", {"status": "failed", "method": method,
                   "stage": stage, "error": str(error)})
        raise
    finally:
        if model is not None:
            del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
