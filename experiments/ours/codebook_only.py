"""比较分位数初始化与初始化后 K-means 更新的标量码本量化。"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig

from quantization.grouping import group_weight, ungroup_weight
from quantization.codebook import encode_scalar, decode_scalar
from quantization.codebook_init import init_scalar_codebook
from utils.model_utils import (
    load_model_and_tokenizer,
    load_tokenizer,
    iter_quantizable_linears,
)
from utils.data_utils import (
    load_local_text_dataset,
    tokenize_text_stream,
    sample_token_windows,
)
from utils.eval_utils import evaluate_ppl


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _cleanup(device):
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()


def _resolve_dtype(source, requested):
    """加载工具接受字符串；CPU 加载时显式保留原模型精度。"""
    if requested != "auto":
        return requested

    config = AutoConfig.from_pretrained(
        str(source),
        local_files_only=True,
    )

    dtype = getattr(config, "dtype", None)

    if dtype is None:
        dtype = getattr(config, "torch_dtype", None)

    if dtype is None:
        dtype = torch.float32

    name = str(dtype).removeprefix("torch.")

    if name not in ("float16", "bfloat16", "float32"):
        raise ValueError(
            f"不支持模型配置中的 dtype：{dtype}"
        )

    return name


def _load_original(source, dtype, args):
    model, _ = load_model_and_tokenizer(
        str(source),
        device="cpu",
        dtype=dtype,
        attn_implementation=args.attn_implementation,
    )

    return model


def _prepare_eval_ids(source, args):
    tokenizer = load_tokenizer(str(source))

    dataset = load_local_text_dataset(
        {"eval": args.eval_files},
        cache_dir=args.cache_dir,
        text_column=args.text_column,
    )

    if args.sampling == "concat":
        ids = tokenize_text_stream(
            dataset["eval"],
            tokenizer,
            text_column=args.text_column,
        )

    else:
        sampled = sample_token_windows(
            dataset["eval"],
            tokenizer,
            mode="document",
            nsamples=args.nsamples,
            seqlen=args.seqlen,
            seed=args.seed,
            text_column=args.text_column,
        )
        ids = sampled["input_ids"]

    return tokenizer, ids.cpu().contiguous()


@torch.no_grad()
def _weight_error(
    reference,
    reconstructed,
    chunk_size,
):
    """对实际保存精度下的全量权重统计 SSE 和参考能量。"""
    reference = reference.reshape(-1)
    reconstructed = reconstructed.reshape(-1)

    error_sum = 0.0
    reference_sum = 0.0

    for start in range(
        0,
        reference.numel(),
        chunk_size,
    ):
        end = min(
            start + chunk_size,
            reference.numel(),
        )

        original = reference[start:end].double()
        restored = reconstructed[start:end].double()

        error_sum += (
            restored - original
        ).square().sum().item()

        reference_sum += (
            original.square().sum().item()
        )

    return error_sum, reference_sum


@torch.no_grad()
def _quantize_layer(
    linear,
    method,
    layer_seed,
    args,
    device,
):
    """
    原始 W
      -> 按组 absmax 归一化
      -> 共享码本量化
      -> 乘回尺度

    只修改 Linear.weight，bias 保持不变。
    """
    original = linear.weight.detach().to(
        device=device,
        dtype=torch.float32,
    )

    groups, group_info = group_weight(
        original,
        args.group_size,
    )

    scales = groups.abs().amax(
        dim=-1,
        keepdim=True,
    )

    # 零组使用 1 作除数，
    # 但保存和重构时仍使用真实尺度 0。
    divisors = torch.where(
        scales > 0,
        scales,
        torch.ones_like(scales),
    )

    normalized = groups / divisors

    codebook, init_info = init_scalar_codebook(
        normalized,
        n_bits=args.n_bit,
        method=method,
        max_iters=args.max_iters,
        tol=args.tol,
        max_samples=args.max_samples,
        seed=layer_seed,
        chunk_size=args.chunk_size,
        return_info=True,
    )

    codes = encode_scalar(
        normalized,
        codebook,
        chunk_size=args.chunk_size,
    )

    reconstructed_groups = (
        decode_scalar(codes, codebook) * scales
    )

    reconstructed = ungroup_weight(
        reconstructed_groups,
        group_info,
    ).to(dtype=linear.weight.dtype)

    if not torch.isfinite(reconstructed).all().item():
        raise ValueError(
            "重构权重包含 NaN 或 inf。"
        )

    error_sum, reference_sum = _weight_error(
        original,
        reconstructed,
        args.chunk_size,
    )

    n_weights = original.numel()

    # 模型主体仍在 CPU。
    # copy_ 支持从计算设备复制回 CPU 参数。
    linear.weight.copy_(reconstructed)

    parameters = {
        "codebook": codebook.cpu(),
        "scales": scales.cpu(),
        "group_info": group_info,
        "weight_dtype": str(linear.weight.dtype),
        "n_bit": args.n_bit,
        "seed": layer_seed,
    }

    if args.save_codes:
        parameters["codes"] = codes.cpu()

    metrics = {
        "weight_shape": list(linear.weight.shape),
        "n_weights": n_weights,
        "weight_mse": error_sum / n_weights,
        "weight_nmse": (
            error_sum / reference_sum
            if reference_sum > 0
            else 0.0
        ),
        "initialization": init_info,
    }

    return (
        parameters,
        metrics,
        error_sum,
        reference_sum,
    )


@torch.no_grad()
def _quantize_model(
    model,
    method,
    args,
    device,
):
    linears = list(iter_quantizable_linears(model))

    if not linears:
        raise ValueError(
            "模型中没有找到待量化的 Linear。"
        )

    # 提前检查所有层的分组约束。
    for name, linear in linears:
        size = (
            linear.in_features
            if args.group_size == -1
            else args.group_size
        )

        assert linear.in_features % size == 0, (
            f"{name}: in_features={linear.in_features} "
            f"不能被 group_size={size} 整除。"
        )

    parameters = {}
    layer_metrics = {}

    total_error = 0.0
    total_reference = 0.0
    total_weights = 0

    for index, (name, linear) in enumerate(linears):
        saved, metrics, error, energy = _quantize_layer(
            linear,
            method,
            args.seed + index,
            args,
            device,
        )

        parameters[name] = saved
        layer_metrics[name] = metrics

        total_error += error
        total_reference += energy
        total_weights += metrics["n_weights"]

        initialization = metrics["initialization"]

        print(
            f"[{index + 1}/{len(linears)}] {name} | "
            f"sample MSE: "
            f"{initialization['initial_mse']:.6e}"
            f" -> {initialization['final_mse']:.6e} | "
            f"weight NMSE: {metrics['weight_nmse']:.6e}",
            flush=True,
        )

    aggregate = {
        "quantized_linear_layers": len(linears),
        "quantized_weights": total_weights,
        "quantized_weight_mse": (
            total_error / total_weights
        ),
        "quantized_weight_nmse": (
            total_error / total_reference
            if total_reference > 0
            else 0.0
        ),
    }

    return parameters, layer_metrics, aggregate


def quantize_init_only(model, args, device):
    """接口一：仅使用分位数初始化得到的码本。"""
    return _quantize_model(
        model,
        "quantile",
        args,
        device,
    )


def quantize_with_kmeans(model, args, device):
    """接口二：相同初始化后，继续执行 Lloyd K-means 更新。"""
    return _quantize_model(
        model,
        "kmeans",
        args,
        device,
    )


@torch.inference_mode()
def _evaluate(model, eval_ids, args, device):
    model.to(device)
    model.eval()
    model.config.use_cache = False

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()

    result = evaluate_ppl(
        model,
        eval_ids,
        seqlen=args.seqlen,
        stride=args.stride,
        drop_last=not args.include_tail,
        max_windows=args.max_windows,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    result["evaluation_seconds"] = (
        time.perf_counter() - started
    )
    result["actual_parameter_dtype"] = str(
        next(model.parameters()).dtype
    )

    if device.type == "cuda":
        result["peak_gpu_allocated_gib"] = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

    return result


def _parse_args():
    parser = argparse.ArgumentParser(
        description="仅码本量化对照实验"
    )

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--models-root",
        default=str(ROOT / "models"),
    )
    parser.add_argument(
        "--method",
        choices=["quantile", "kmeans", "both"],
        default="both",
    )

    parser.add_argument("--n-bit", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--max-iters", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=262144,
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=65536,
    )
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--dtype",
        choices=[
            "auto",
            "float16",
            "bfloat16",
            "float32",
        ],
        default="auto",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=["sdpa", "eager"],
        default="sdpa",
    )
    parser.add_argument("--cpu-threads", type=int, default=4)

    parser.add_argument(
        "--eval-files",
        nargs="+",
        required=True,
    )
    parser.add_argument("--text-column", default="text")
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "cache" / "datasets"),
    )
    parser.add_argument(
        "--sampling",
        choices=["concat", "document"],
        default="concat",
    )
    parser.add_argument("--nsamples", type=int, default=128)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--include-tail", action="store_true")
    parser.add_argument("--max-windows", type=int, default=None)

    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--save-codes", action="store_true")

    parser.add_argument(
        "--results-root",
        default=str(
            ROOT / "results" / "ours" / "codebook_only"
        ),
    )
    parser.add_argument(
        "--checkpoints-root",
        default=str(
            ROOT / "checkpoints" / "ours" / "codebook_only"
        ),
    )
    parser.add_argument("--run-name", default=None)

    return parser.parse_args()


def main():
    args = _parse_args()

    for name in (
        "cpu_threads",
        "max_iters",
        "max_samples",
        "chunk_size",
        "seqlen",
        "nsamples",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} 必须大于 0。")

    if args.group_size != -1 and args.group_size <= 0:
        raise ValueError(
            "group_size 必须为 -1 或正整数。"
        )

    if not 1 <= args.n_bit <= 8:
        raise ValueError("n_bit 必须为 1～8。")

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)

    if device.type not in ("cpu", "cuda"):
        raise ValueError("当前只支持 CPU/CUDA。")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用。")

        torch.cuda.get_device_properties(device)
        torch.cuda.set_device(device)

    source = Path(args.model).expanduser()

    if not source.is_dir():
        source = (
            Path(args.models_root).expanduser()
            / args.model
        )

    source = source.resolve()
    dtype = _resolve_dtype(source, args.dtype)

    tag = args.run_name or (
        f"w{args.n_bit}-g{args.group_size}-seed{args.seed}"
    )

    if (
        tag in (".", "..")
        or Path(tag).name != tag
    ):
        raise ValueError(
            "run-name 必须是单个目录名称。"
        )

    results_dir = (
        Path(args.results_root).expanduser().resolve()
        / source.name
        / tag
    )
    checkpoints_dir = (
        Path(args.checkpoints_root).expanduser().resolve()
        / source.name
        / tag
    )

    for directory in (results_dir, checkpoints_dir):
        if directory.exists() and (
            not directory.is_dir()
            or any(directory.iterdir())
        ):
            raise FileExistsError(
                f"输出位置非空：{directory}；"
                "请用 --run-name 指定新名称。"
            )

    tokenizer, eval_ids = _prepare_eval_ids(
        source,
        args,
    )

    evaluation = {
        "files": args.eval_files,
        "sampling": args.sampling,
        "text_column": args.text_column,
        "input_shape": list(eval_ids.shape),
        "seqlen": args.seqlen,
        "stride": args.stride,
        "drop_last": not args.include_tail,
        "max_windows": args.max_windows,
        "input_ids_sha256": hashlib.sha256(
            eval_ids.numpy().tobytes()
        ).hexdigest(),
    }

    summary = {
        "experiment": "codebook_only",
        "source_model": str(source),
        "n_bit": args.n_bit,
        "group_size": args.group_size,
        "dtype": dtype,
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
        "normalization": "per_group_absmax",
        "codebook_sharing": "per_linear",
        "evaluation": evaluation,
        "arguments": vars(args),
        "results": {},
    }

    _write_json(
        results_dir / "config.json",
        summary,
    )

    print(
        f"结果目录：{results_dir}",
        flush=True,
    )
    print(
        f"模型目录：{checkpoints_dir}",
        flush=True,
    )

    baseline_ppl = None

    if not args.skip_baseline:
        print("\n评测原始模型...", flush=True)

        model = _load_original(
            source,
            dtype,
            args,
        )

        try:
            baseline = _evaluate(
                model,
                eval_ids,
                args,
                device,
            )

            baseline["method"] = "baseline"
            baseline["evaluation"] = evaluation
            baseline_ppl = baseline["ppl"]

            _write_json(
                results_dir / "baseline.json",
                baseline,
            )
            summary["results"]["baseline"] = baseline

        finally:
            del model
            _cleanup(device)

        _write_json(
            results_dir / "summary.json",
            summary,
        )

    methods = (
        ["quantile", "kmeans"]
        if args.method == "both"
        else [args.method]
    )

    for method in methods:
        print(
            f"\n开始 {method}：重新加载原始模型。",
            flush=True,
        )

        model = _load_original(
            source,
            dtype,
            args,
        )

        try:
            started = time.perf_counter()

            quantizer = (
                quantize_init_only
                if method == "quantile"
                else quantize_with_kmeans
            )

            parameters, layers, aggregate = quantizer(
                model,
                args,
                device,
            )

            quantization_seconds = (
                time.perf_counter() - started
            )

            variant_dir = results_dir / method
            checkpoint = checkpoints_dir / method

            checkpoint.mkdir(
                parents=True,
                exist_ok=True,
            )

            model.save_pretrained(
                str(checkpoint),
                safe_serialization=True,
                max_shard_size="2GB",
            )
            tokenizer.save_pretrained(str(checkpoint))

            torch.save(
                {
                    "format": "cmcquant.scalar_codebook.params.v1",
                    "layers": parameters,
                },
                checkpoint / "codebook_params.pt",
            )
            del parameters

            _write_json(
                variant_dir / "layers.json",
                layers,
            )
            del layers

            prepared = {
                "format": "cmcquant.codebook_only.fake_quant.v1",
                "method": method,
                "source_model": str(source),
                "n_bit": args.n_bit,
                "group_size": args.group_size,
                "storage": "dequantized_float",
                "packed": False,
                "saved_uint8_codes": args.save_codes,
                "quantization_seconds": quantization_seconds,
                **aggregate,
            }

            _write_json(
                checkpoint / "codebook_run.json",
                prepared,
            )

            metrics = _evaluate(
                model,
                eval_ids,
                args,
                device,
            )

            metrics.update(prepared)
            metrics["checkpoint"] = str(checkpoint)
            metrics["evaluation"] = evaluation

            if baseline_ppl is not None:
                metrics["ppl_increase"] = (
                    metrics["ppl"] - baseline_ppl
                )

            _write_json(
                variant_dir / "metrics.json",
                metrics,
            )

            summary["results"][method] = metrics

            _write_json(
                results_dir / "summary.json",
                summary,
            )

            print(
                json.dumps(
                    metrics,
                    ensure_ascii=False,
                    indent=2,
                ),
                flush=True,
            )

        finally:
            del model
            _cleanup(device)

    print(
        f"\n全部完成：{results_dir / 'summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()