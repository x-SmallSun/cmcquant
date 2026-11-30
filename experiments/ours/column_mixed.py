"""列混合精度码本 + 可学习裁剪：原模型评分、训练集校准、测试集 PPL。"""

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig

from ours.calibrate import calibrate_model
from ours.column_gptq import validate_error_compensation
from ours.column_mixed_model import load_model_column_scores
from ours.column_scoring import (collect_model_column_scores, load_model_column_statistics,
                                 scores_from_column_statistics)
from ours.score_methods import SCORE_METHODS, validate_score_parameters
from quantization.codebook_rows import validate_codebook_rows
from utils.data_utils import load_local_text_dataset, sample_token_windows, tokenize_text_stream
from utils.eval_utils import evaluate_ppl
from utils.model_utils import load_model_and_tokenizer, resolve_model_path, load_tokenizer
from experiments.ours.result_cache import (acquire_lock, protect_output, source_hashes,
    find_completed, check_result)
from utils.calibration_augmentation import (add_calibration_augmentation_args,
    validate_calibration_augmentation_args, augment_calibration_from_args)


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def _hash_ids(ids):
    return hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()


def _save_inference_model(model, tokenizer, output, metadata):
    """只由 --save-model 调用；保存固化模型，不序列化校准包装层或Python模块对象。"""
    destination = Path(output)/"model"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"模型目录已存在且非空，请使用新的 --output-dir：{destination}")
    destination.mkdir(parents=True, exist_ok=True)
    if metadata["arguments"]["inference_format"] == "packed":
        from ours.inference_model import export_packed_model_state
        model.config.save_pretrained(str(destination))
        torch.save(export_packed_model_state(model, cpu=True), destination/"packed_model.pt")
        storage = "bitpacked_codebook"
    else:
        model.save_pretrained(str(destination), safe_serialization=True, max_shard_size="5GB")
        storage = "dequantized_float"
    tokenizer.save_pretrained(str(destination))
    _write_json(destination/"inference_metadata.json", {
        "source_model": metadata["source_model"], "method": metadata["method"],
        "inference_format": metadata["arguments"]["inference_format"], "storage": storage,
        "codebook_rows": metadata["codebook_rows"],
        "codebook_weighting": metadata["codebook_weighting"],
        "codebook_init_weighting": metadata["codebook_init_weighting"],
        "score_method": metadata["score_method"],
        "score_parameters": metadata.get("score_parameters", {}),
        "error_compensation": metadata.get("error_compensation", "none"),
        "gptq_parameters": metadata.get("gptq_parameters"),
        "calibration": metadata.get("calibration"),
        "packed_state_file": "packed_model.pt" if storage == "bitpacked_codebook" else None,
        "arguments": metadata["arguments"],
    })
    return str(destination)


def _cleanup(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _gptq_kwargs(args):
    return ({"block_size": args.gptq_block_size, "damp_percent": args.gptq_damp_percent,
             "column_order": args.gptq_column_order} if args.error_compensation == "gptq" else None)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--models-root", default=str(ROOT / "models"))
    parser.add_argument("--calib-files", nargs="+", required=True)
    parser.add_argument("--eval-files", nargs="+", default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--cache-dir", default=str(ROOT / "cache" / "datasets"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--rerun", action="store_true", help="显式重新运行；必须使用未完成的新输出目录，不覆盖已有PPL")
    parser.add_argument("--save-model", action="store_true",
                        help="显式保存固化后的模型到output-dir/model；默认只保存JSON统计")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"],
                        default="auto")
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nsamples", type=int, default=32,
                        help="训练集校准窗口数，评分也使用这些窗口")
    parser.add_argument("--calib-seqlen", type=int, default=512)
    parser.add_argument("--calib-sampling", choices=["concat", "document"], default="concat")
    add_calibration_augmentation_args(parser)
    parser.add_argument("--batch-size", type=int, default=1, help="裁剪校准的 batch size；评分始终逐样本")
    parser.add_argument("--bits", type=int, nargs="+", default=[3, 4, 6])
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.20, 0.70, 0.10])
    parser.add_argument("--target-avg-bits", type=float, default=4.0)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--init-method", choices=["quantile", "kmeans"], default="kmeans")
    parser.add_argument("--codebook-weighting", choices=["none", "score"], default="none",
                        help="选择Lloyd中心更新是否使用当前列评分；初始化策略由codebook-init-weighting控制")
    parser.add_argument("--codebook-init-weighting", choices=["none", "score"], default=None,
                        help="独立选择普通或加权分位数初始化；省略时沿用codebook-weighting，保留旧行为")
    parser.add_argument("--codebook-rows", type=int, default=-1,
                        help="-1整矩阵每位宽一套码本；正整数为每若干输出行各自一套码本，末段允许不足行数")
    parser.add_argument("--max-iters", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--max-samples", type=int, default=262144)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--min-ratio", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--error-compensation", choices=["none", "gptq"], default="none",
                        help="gptq在裁剪结束后固定码本/尺度并逐列反馈；要求码本初始化和更新均不加权")
    parser.add_argument("--gptq-block-size", type=int, default=128,
                        help="GPTQ跨列反馈的计算块大小；不改变一次量化一列的规则或权重分组")
    parser.add_argument("--gptq-damp-percent", type=float, default=0.01,
                        help="输入二阶矩对角均值的阻尼比例，仅gptq启用时使用")
    parser.add_argument("--gptq-column-order", choices=["high-to-low", "original"], default="high-to-low",
                        help="反馈时的列处理顺序；high-to-low按位宽降序，同位宽按原始列号升序")
    score_inputs = parser.add_mutually_exclusive_group()
    score_inputs.add_argument("--score-dirs", nargs="+", default=None,
                              help="兼容旧入口：直接使用已有最终分数，不按 score-method 重算")
    score_inputs.add_argument("--score-stat-dirs", nargs="+", default=None,
                              help="读取原始列统计，按 score-method 重算分数，验证模型/dtype/校准token一致")
    parser.add_argument("--score-method", choices=SCORE_METHODS, default="hybrid")
    parser.add_argument("--score-power", type=float, default=None,
                        help="gradient_power须显式指定p>0；对绝对梯度列均值取p次幂再归一化，例如0.5")
    parser.add_argument("--hessian-alpha", type=float, default=None,
                        help="hessian_fisher/hessian_gradient须显式指定a∈[0,0.5]；另一项系数为1-a，二者分别按矩阵内总和归一化")
    parser.add_argument("--score-seed", type=int, default=None, help="随机评分种子；默认沿用 seed，不改变校准种子")
    parser.add_argument("--collect-all-score-statistics", action="store_true",
                        help="一次前向反向收集全部评分所需向量，供后续复用")
    parser.add_argument("--score-only", action="store_true", help="只导出列统计和评分，不量化、不测PPL")
    parser.add_argument("--score-loss-scale", type=float, default=None,
                        help="仅影响评分数值稳定性；统计前除回，默认 FP16=128，其余=1")
    parser.add_argument("--sampling", choices=["concat", "document"], default="concat")
    parser.add_argument("--eval-nsamples", type=int, default=128, help="仅 document 评测使用")
    parser.add_argument("--seqlen", type=int, default=4096, help="最终 PPL 评测窗口长度")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--include-tail", action="store_true")
    parser.add_argument("--inference-format", choices=["dense", "packed"], default="dense",
                        help="dense 固化浮点权重；packed 用位打包码本参考后端前向")
    return parser.parse_args(argv)


def _validate_args(args):
    if args.codebook_init_weighting is None:
        args.codebook_init_weighting = args.codebook_weighting
    if args.codebook_init_weighting not in ("none", "score"):
        raise ValueError("codebook_init_weighting 应为 none 或 score。")
    validate_error_compensation(args.error_compensation, _gptq_kwargs(args))
    if args.error_compensation == "gptq" and (
            args.codebook_weighting != "none" or args.codebook_init_weighting != "none"):
        raise ValueError("码本GPTQ实验请使用--codebook-init-weighting none --codebook-weighting none；分数仅分配位宽。")
    validate_score_parameters(args.score_method, args.hessian_alpha, score_power=args.score_power)
    validate_calibration_augmentation_args(args)
    validate_codebook_rows(args.codebook_rows)
    if args.score_only and args.save_model:
        raise ValueError("--score-only 未生成量化模型，不能同时指定 --save-model。")
    if not args.score_only and not args.eval_files:
        raise ValueError("PPL 评测须指定 --eval-files；仅评分可使用 --score-only。")
    if args.score_dirs and (args.score_method != "hybrid" or args.collect_all_score_statistics):
        raise ValueError("--score-dirs 直接读取已有分数；切换评分请用 --score-stat-dirs，收集统计请去掉缓存参数。")
    if args.score_stat_dirs and args.collect_all_score_statistics:
        raise ValueError("复用缓存时不能补收缺失统计；请另用 --score-only --collect-all-score-statistics 收集。")
    if args.calib_augment != "none" and args.score_dirs:
        raise ValueError("续写校准请现算评分，或用--score-stat-dirs验证合并token一致；旧--score-dirs不验证校准token。")
    for name in ("cpu_threads", "nsamples", "batch_size", "group_size", "max_iters",
                 "max_samples", "chunk_size", "eval_nsamples"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} 必须大于 0。")
    if args.seqlen < 2 or args.calib_seqlen < 2 or args.epochs < 0:
        raise ValueError("seqlen/calib_seqlen 至少为 2，epochs 不能为负。")
    if args.stride is not None and not 1 <= args.stride <= args.seqlen:
        raise ValueError("stride 应在 [1, seqlen] 内。")
    if (len(args.bits) != len(args.ratios) or not 1 <= len(args.bits) <= 3
            or len(set(args.bits)) != len(args.bits)
            or any(not 1 <= bit <= 8 for bit in args.bits)):
        raise ValueError("bits/ratios 长度须相同，支持 1~3 种互不重复的 1~8 bit 位宽。")
    if (any(not math.isfinite(ratio) or ratio < 0 for ratio in args.ratios)
            or not math.isclose(sum(args.ratios), 1.0, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("ratios 必须有限、非负且总和为 1。")
    active = [bit for bit, ratio in zip(args.bits, args.ratios) if ratio > 0]
    if not math.isfinite(args.target_avg_bits) or not min(active) <= args.target_avg_bits <= max(active):
        raise ValueError("目标平均位宽必须位于有效候选位宽范围内。")
    for name in ("lr", "max_grad_norm"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} 必须为有限正数。")
    if not math.isfinite(args.tol) or args.tol < 0 or not 0 < args.min_ratio < 1:
        raise ValueError("tol 应为非负有限数，min_ratio 应在 (0, 1) 内。")
    if args.score_loss_scale is not None and (
        not math.isfinite(args.score_loss_scale) or args.score_loss_scale <= 0
    ):
        raise ValueError("score_loss_scale 必须为有限正数。")


def _configured_dtype(config, requested):
    if requested != "auto":
        return requested
    dtype = getattr(config, "dtype", None)
    if dtype is None:
        dtype = getattr(config, "torch_dtype", None)
    result = str(dtype or torch.float32).removeprefix("torch.")
    if result not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"当前不支持配置中的 dtype={result}。")
    return result


def _prepare_data(tokenizer, args):
    calib = load_local_text_dataset(
        {"calib": args.calib_files}, cache_dir=args.cache_dir, text_column=args.text_column,
    )["calib"]
    sampled = sample_token_windows(
        calib, tokenizer, mode=args.calib_sampling, nsamples=args.nsamples,
        seqlen=args.calib_seqlen, seed=args.seed, text_column=args.text_column,
    )
    calib_ids = sampled["input_ids"].cpu().long().contiguous()
    if args.score_only:
        return calib_ids, None, sampled["metadata"]
    evaluation = load_local_text_dataset(
        {"eval": args.eval_files}, cache_dir=args.cache_dir, text_column=args.text_column,
    )["eval"]
    if args.sampling == "concat":
        eval_ids = tokenize_text_stream(evaluation, tokenizer, text_column=args.text_column)
    else:
        eval_ids = sample_token_windows(
            evaluation, tokenizer, mode="document", nsamples=args.eval_nsamples,
            seqlen=args.seqlen, seed=args.seed, text_column=args.text_column,
        )["input_ids"]
    eval_ids = eval_ids.cpu().long().contiguous()
    return calib_ids, eval_ids, sampled["metadata"]


def _allocation_summary(calibration):
    layers = [layer for block in calibration["blocks"]
              for layer in block["initialization"].values()]
    count = sum(layer["allocation"]["weight_count"] for layer in layers)
    payload = sum(layer["allocation"]["theoretical_weight_index_bits"] for layer in layers)
    packed = calibration.get("inference_format", "dense") == "packed"
    return {
        "quantized_linear_layers": len(layers),
        "quantized_weight_count": count,
        "actual_avg_index_bits_per_quantized_weight": payload / count,
        "theoretical_weight_index_bits": payload,
        "storage": "bitpacked_codebook" if packed else "dequantized_float", "packed": packed,
        "inference_backend": "pytorch_segmented_reference" if packed else "dense_linear",
    }


def main(argv=None):
    args = parse_args(argv)
    _validate_args(args)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("只支持 CPU/CUDA。")

    source = resolve_model_path(args.model, models_root=args.models_root)
    output = Path(args.output_dir).expanduser().resolve()
    for directory in (args.score_dirs or args.score_stat_dirs or []):
        if (output/"column_scores").resolve() == Path(directory).expanduser().resolve():
            raise ValueError("输出列评分目录与输入缓存相同；请使用独立的 output-dir 保留原缓存。")
    config = AutoConfig.from_pretrained(str(source), local_files_only=True)
    dtype = _configured_dtype(config, args.dtype)
    protect_output(output, args, source, dtype)
    limit = getattr(config, "max_position_embeddings", None)
    if not args.score_only and isinstance(limit, int) and args.seqlen > limit:
        summary = {"status": "skipped_context_limit", "source_model": str(source),
                   "requested_ppl_seqlen": args.seqlen, "max_position_embeddings": limit}
        _write_json(output / "summary.json", summary)
        print(f"跳过 {source.name}：PPL 窗口 {args.seqlen} 超过模型上限 {limit}。", flush=True)
        return summary
    if isinstance(limit, int) and args.calib_seqlen > limit:
        raise ValueError("校准窗口超过模型上下文上限。")
    metadata = {"source_model": str(source), "arguments": vars(args),
                "resolved_dtype": dtype, "torch_version": str(torch.__version__),
                "transformers_version": transformers.__version__,
                "method": "column_mixed_codebook_learnable_clipping"}
    metadata["codebook_weighting"] = args.codebook_weighting
    metadata["codebook_init_weighting"] = args.codebook_init_weighting
    metadata["codebook_rows"] = args.codebook_rows
    metadata["error_compensation"] = args.error_compensation
    metadata["gptq_parameters"] = _gptq_kwargs(args)
    metadata["score_usage"] = ("column_bit_allocation_only" if args.codebook_weighting == "none"
                               and args.codebook_init_weighting == "none"
                               else "column_bit_allocation_and_codebook_weighting")
    algorithm_sources = source_hashes()
    metadata["algorithm_sources"] = algorithm_sources
    model = None
    stage = "cache_check"
    run_lock = acquire_lock(args, source, dtype)
    prefetched = None
    try:
        if not args.score_only and args.calib_augment == "none" and not args.rerun:
            tokenizer = load_tokenizer(str(source))
            prefetched = _prepare_data(tokenizer, args)
            cached = find_completed(args, source, dtype, _hash_ids(prefetched[0]),
                                    _hash_ids(prefetched[1]), algorithm_sources,
                                    {"torch_version":str(torch.__version__), "transformers_version":transformers.__version__})
            if cached is not None:
                print(f"复用已完成结果：{cached[0]}，PPL={cached[1]['ppl']}；未加载模型权重、未重复评分/校准/评测。", flush=True)
                return cached[1]
        if (output/"metrics.json").exists():
            raise FileExistsError(f"输出目录已有结果但未通过复用检查，拒绝覆盖：{output}")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA 不可用。")
            index = 0 if device.index is None else device.index
            if not 0 <= index < torch.cuda.device_count():
                raise ValueError("device 超出可见 GPU 范围；设置 CUDA_VISIBLE_DEVICES 后请使用逻辑编号。")
            device = torch.device("cuda", index)
            torch.cuda.set_device(device)
        stage = "loading"
        print(f"加载原始模型到 CPU：{source}，dtype={dtype}", flush=True)
        model, tokenizer = load_model_and_tokenizer(
            str(source), device="cpu", dtype=dtype,
            attn_implementation=args.attn_implementation,
        )
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        calib_ids, eval_ids, origins = prefetched if prefetched is not None else _prepare_data(tokenizer, args)
        stage = "calibration_data"
        calib_ids, augmentation = augment_calibration_from_args(
            model, tokenizer, calib_ids, args, source_model=source, device=device)
        if not args.score_only and args.sampling == "concat" and eval_ids.shape[1] < args.seqlen and not args.include_tail:
            raise ValueError("评测 token 少于一个完整窗口；请提供更多测试文本。")
        metadata.update({
            "calibration": {"input_shape": list(calib_ids.shape),
                            "input_ids_sha256": _hash_ids(calib_ids), "sampling": origins,
                            "augmentation": augmentation},
        })
        if not args.score_only:
            metadata["evaluation"] = {"input_shape": list(eval_ids.shape),
                           "input_ids_sha256": _hash_ids(eval_ids), "sampling": args.sampling,
                           "seqlen": args.seqlen, "stride": args.stride or args.seqlen,
                           "drop_last": not args.include_tail}
        if not args.score_only and not args.rerun:
            cached = find_completed(args, source, dtype, _hash_ids(calib_ids), _hash_ids(eval_ids),
                                    algorithm_sources, {"torch_version":str(torch.__version__),
                                    "transformers_version":transformers.__version__})
            if cached is not None:
                print(f"复用已完成结果：{cached[0]}，PPL={cached[1]['ppl']}；跳过评分/校准/评测。", flush=True)
                return cached[1]
        _write_json(output/"calibration_data.json", augmentation)
        _write_json(output / "config.json", metadata)

        stage = "scoring"
        score_seed = args.seed if args.score_seed is None else args.score_seed
        cache_context = {"source_model": str(source), "dtype": dtype,
                         "calibration_input_ids_sha256": _hash_ids(calib_ids),
                         "attn_implementation": args.attn_implementation}
        if args.score_dirs:
            print("读取覆盖全部 block 的列分数。", flush=True)
            block_path = "model.decoder.layers" if config.model_type == "opt" else "model.layers"
            scores = load_model_column_scores(model, args.score_dirs, block_path=block_path)
            scoring = {"source": "existing_column_score_files",
                       "score_method": "external", "score_seed": None,
                       "directories": [str(Path(path).expanduser().resolve()) for path in args.score_dirs],
                       "num_linear_layers": len(scores)}
            layers = {name: {"weight_name": name+".weight", "shape": list(model.get_submodule(name).weight.shape),
                             "score_method": "external", "column_statistics": {"mean_score": value.tolist()}}
                      for name, value in scores.items()}
        elif args.score_stat_dirs:
            print(f"复用原始列统计，计算 {args.score_method} 分数。", flush=True)
            statistics, provenance = load_model_column_statistics(
                model, args.score_stat_dirs, expected_context=cache_context)
            scores, scoring = scores_from_column_statistics(
                model, statistics, method=args.score_method, seed=score_seed,
                hessian_alpha=args.hessian_alpha, score_power=args.score_power)
            scoring.update(provenance)
            layers = scoring.pop("layers")
            del statistics
        else:
            print(f"在原始模型上收集 {args.score_method} 列评分所需统计。", flush=True)
            scores, scoring = collect_model_column_scores(
                model, calib_ids, device=device, loss_scale=args.score_loss_scale,
                method=args.score_method, seed=score_seed, collect_all=args.collect_all_score_statistics,
                hessian_alpha=args.hessian_alpha,
                score_power=args.score_power,
            )
            layers = scoring.pop("layers")
        score_root = output / "column_scores"
        for name, layer in layers.items():
            _write_json(score_root / "layers" / f"{name}.json", layer)
        _write_json(score_root / "config.json", {**scoring, **cache_context, "seed": args.seed})
        del layers
        _write_json(output / "scoring.json", scoring)
        metadata["score_method"] = scoring["score_method"]
        metadata["score_parameters"] = scoring.get("score_parameters", {})
        metadata["score_seed"] = scoring["score_seed"]
        metadata["codebook_score_method"] = scoring["score_method"] if (
            args.codebook_weighting == "score" or args.codebook_init_weighting == "score") else None
        _write_json(output / "config.json", metadata)
        model.to(device="cpu")
        _cleanup(device)

        if args.score_only:
            summary = {"status": "scored", "source_model": str(source),
                       "error_compensation": args.error_compensation,
                       "gptq_parameters": _gptq_kwargs(args),
                       "codebook_init_weighting": args.codebook_init_weighting,
                       "codebook_weighting": args.codebook_weighting,
                       "score_parameters": metadata["score_parameters"],
                       "score_method": scoring["score_method"], "score_seed": scoring["score_seed"],
                       "num_linear_layers": len(scores), "statistics_directory": str(score_root),
                       "quantization": False, "ppl_evaluation": False}
            _write_json(output/"summary.json", summary)
            print(f"评分完成：{score_root}；未执行量化或 PPL。", flush=True)
            return summary

        stage = "calibration"
        print("按列分配精度，初始化码本并进行双通路逐块裁剪校准。", flush=True)
        model, calibration = calibrate_model(
            model, calib_ids, device=str(device), batch_size=args.batch_size,
            epochs=args.epochs, learning_rate=args.lr, max_grad_norm=args.max_grad_norm,
            seed=args.seed, column_scores=scores,
            inference_format=args.inference_format,
            error_compensation=args.error_compensation,
            gptq_kwargs=_gptq_kwargs(args),
            quantization_kwargs={
                "bit_ratios": dict(zip(args.bits, args.ratios)),
                "target_avg_bits": args.target_avg_bits, "group_size": args.group_size,
                "init_method": args.init_method, "max_iters": args.max_iters, "tol": args.tol,
                "max_samples": args.max_samples, "chunk_size": args.chunk_size,
                "min_ratio": args.min_ratio,
                "codebook_weighting": args.codebook_weighting,
                "codebook_init_weighting": args.codebook_init_weighting,
                "codebook_rows": args.codebook_rows,
            },
        )
        _write_json(output / "calibration.json", calibration)
        allocation = _allocation_summary(calibration)
        if args.inference_format == "packed":
            from ours.inference_model import packed_model_storage
            _write_json(output / "storage.json", packed_model_storage(model))
        del scores
        _cleanup(device)

        saved_model = None
        if args.save_model:
            stage = "saving_model"
            saved_model = _save_inference_model(model, tokenizer, output, metadata)

        stage = "evaluation"
        model.to(device=device)
        model.eval()
        model.config.use_cache = False
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        print(f"评测最终量化模型：seqlen={args.seqlen}，stride={args.stride or args.seqlen}", flush=True)
        started = time.perf_counter()
        metrics = evaluate_ppl(
            model, eval_ids, seqlen=args.seqlen, stride=args.stride,
            drop_last=not args.include_tail,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        metrics.update({
            "method": metadata["method"], "source_model": str(source), "device": str(device),
            "error_compensation": args.error_compensation,
            "gptq_parameters": _gptq_kwargs(args), "score_usage": metadata["score_usage"],
            "score_method": scoring["score_method"], "score_seed": scoring["score_seed"],
            "score_parameters": metadata["score_parameters"],
            "codebook_weighting": args.codebook_weighting,
            "codebook_init_weighting": args.codebook_init_weighting,
            "codebook_rows": args.codebook_rows,
            "codebook_score_method": metadata["codebook_score_method"],
            "model_persisted": saved_model is not None, "saved_model": saved_model,
            "actual_parameter_dtype": str(next(model.parameters()).dtype),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "parameter_tensor_gib": sum(p.numel()*p.element_size() for p in model.parameters()) / 1024**3,
            "buffer_tensor_gib": sum(b.numel()*b.element_size() for b in model.buffers()) / 1024**3,
            "evaluation_seconds": time.perf_counter() - started,
            "evaluation": metadata["evaluation"], "eval_files": args.eval_files,
            "calibration_data": augmentation,
            "torch_version": metadata["torch_version"],
            "transformers_version": metadata["transformers_version"],
            **allocation,
        })
        if device.type == "cuda":
            metrics["gpu_name"] = torch.cuda.get_device_name(device)
            metrics["peak_gpu_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
        _write_json(output / "metrics.json", metrics)
        summary = {"status": "complete", "source_model": str(source),
                   "error_compensation": args.error_compensation,
                   "gptq_parameters": _gptq_kwargs(args), "score_usage": metadata["score_usage"],
                   "codebook_weighting": args.codebook_weighting,
                   "codebook_init_weighting": args.codebook_init_weighting,
                   "codebook_rows": args.codebook_rows,
                   "codebook_score_method": metadata["codebook_score_method"],
                   "model_persisted": saved_model is not None, "saved_model": saved_model,
                   "score_method": scoring["score_method"], "score_seed": scoring["score_seed"],
                   "score_parameters": metadata["score_parameters"],
                   "ppl": metrics["ppl"], "seqlen": args.seqlen, **allocation,
                   "metrics_file": str(output / "metrics.json"),
                   "calibration_file": str(output / "calibration.json"),
                   "scoring_file": str(output / "scoring.json")}
        _write_json(output / "summary.json", summary)
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        print(f"完成：{output}", flush=True)
        return metrics
    except Exception as error:
        if not (output/"metrics.json").exists():
            _write_json(output / "summary.json", {
                "status": "failed", "stage": stage, "error": str(error),
                "source_model": str(source),
            })
        raise
    finally:
        if model is not None:
            del model
            _cleanup(device)
        run_lock.close()


if __name__ == "__main__":
    main()
