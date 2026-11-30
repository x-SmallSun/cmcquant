"""码本 + 可学习裁剪实验：训练集校准，测试集 PPL。"""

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
from utils.data_utils import (
    load_local_text_dataset,
    sample_token_windows,
    tokenize_text_stream,
)
from utils.eval_utils import evaluate_ppl
from utils.model_utils import (
    load_model_and_tokenizer,
    load_tokenizer,
)


ROOT = Path(__file__).resolve().parents[2]


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def _hash_ids(ids):
    return hashlib.sha256(
        ids.numpy().tobytes()
    ).hexdigest()


def _cleanup(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _resolve_dtype(source, requested):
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

    if name not in (
        "float16",
        "bfloat16",
        "float32",
    ):
        raise ValueError(
            f"不支持的模型 dtype：{dtype}"
        )

    return name


def _load_original(source, dtype, args):
    print(
        f"加载原始模型到 CPU：{source}，"
        f"dtype={dtype}",
        flush=True,
    )

    model, _ = load_model_and_tokenizer(
        str(source),
        device="cpu",
        dtype=dtype,
        attn_implementation=args.attn_implementation,
    )

    return model


def _prepare_data(source, args):
    tokenizer = load_tokenizer(str(source))

    eval_dataset = load_local_text_dataset(
        {"eval": args.eval_files},
        cache_dir=args.cache_dir,
        text_column=args.text_column,
    )["eval"]

    if args.sampling == "concat":
        eval_ids = tokenize_text_stream(
            eval_dataset,
            tokenizer,
            text_column=args.text_column,
        )
    else:
        sampled = sample_token_windows(
            eval_dataset,
            tokenizer,
            mode="document",
            nsamples=args.eval_nsamples,
            seqlen=args.seqlen,
            seed=args.seed,
            text_column=args.text_column,
        )
        eval_ids = sampled["input_ids"]

    eval_ids = (
        eval_ids.detach()
        .cpu()
        .long()
        .contiguous()
    )

    # 分开加载，允许校准集与评测集来自不同数据源。
    calib_dataset = load_local_text_dataset(
        {"calib": args.calib_files},
        cache_dir=args.cache_dir,
        text_column=args.text_column,
    )["calib"]

    sampled = sample_token_windows(
        calib_dataset,
        tokenizer,
        mode=args.calib_sampling,
        nsamples=args.nsamples,
        seqlen=args.calib_seqlen,
        seed=args.seed,
        text_column=args.text_column,
    )

    calib_ids = (
        sampled["input_ids"]
        .detach()
        .cpu()
        .long()
        .contiguous()
    )

    expected_shape = (
        args.nsamples,
        args.calib_seqlen,
    )

    if tuple(calib_ids.shape) != expected_shape:
        raise ValueError(
            f"校准 token 形状为 {tuple(calib_ids.shape)}，"
            f"预期 {expected_shape}。"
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
        "input_ids_sha256": _hash_ids(eval_ids),
    }

    calibration = {
        "files": args.calib_files,
        "sampling": args.calib_sampling,
        "text_column": args.text_column,
        "input_shape": list(calib_ids.shape),
        "input_ids_sha256": _hash_ids(calib_ids),
    }

    return (
        calib_ids,
        eval_ids,
        calibration,
        evaluation,
    )


def _load_reference(
    path,
    source,
    dtype,
    args,
    evaluation,
):
    """可选：读取并检查之前 codebook_only 的结果。"""
    if path is None:
        return None

    path = Path(path).expanduser().resolve()
    config_path = (
        path.parent.parent / "config.json"
    )

    reference = json.loads(
        path.read_text(encoding="utf-8")
    )
    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    mismatches = []

    expected = {
        "method": args.init_method,
        "source_model": str(source),
        "n_bit": args.n_bit,
        "group_size": args.group_size,
        "actual_parameter_dtype": f"torch.{dtype}",
    }

    for key, value in expected.items():
        if reference.get(key) != value:
            mismatches.append(key)

    old_args = config.get("arguments", {})

    for key in (
        "seed",
        "max_iters",
        "tol",
        "max_samples",
        "chunk_size",
        "attn_implementation",
    ):
        if old_args.get(key) != getattr(args, key):
            mismatches.append(key)

    old_evaluation = reference.get(
        "evaluation", {}
    )

    for key in (
        "input_ids_sha256",
        "input_shape",
        "sampling",
        "text_column",
        "seqlen",
        "stride",
        "drop_last",
        "max_windows",
    ):
        if old_evaluation.get(key) != evaluation[key]:
            mismatches.append(
                f"evaluation.{key}"
            )

    if config.get("torch_version") != str(
        torch.__version__
    ):
        mismatches.append("torch_version")

    if (
        config.get("transformers_version")
        != transformers.__version__
    ):
        mismatches.append(
            "transformers_version"
        )

    if mismatches:
        raise ValueError(
            "码本对照结果的设置不匹配："
            + ", ".join(mismatches)
            + "。请使用匹配的结果，"
            "或省略 --codebook-reference。"
        )

    if not math.isfinite(reference["ppl"]):
        raise ValueError(
            "码本对照 PPL 不是有限数。"
        )

    return {
        "path": str(path),
        "method": reference["method"],
        "ppl": reference["ppl"],
    }


@torch.inference_mode()
def _evaluate(model, eval_ids, args, device):
    model.to(device=device)
    model.eval()
    model.config.use_cache = False

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(
            device
        )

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
    result["parameter_count"] = sum(
        p.numel()
        for p in model.parameters()
    )
    result["parameter_tensor_gib"] = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    ) / 1024**3

    if device.type == "cuda":
        result["peak_gpu_allocated_gib"] = (
            torch.cuda.max_memory_allocated(
                device
            ) / 1024**3
        )

    return result


def _parse_args():
    parser = argparse.ArgumentParser(
        description="码本 + 可学习裁剪 PPL 实验"
    )

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--models-root",
        default=str(ROOT / "models"),
    )

    parser.add_argument(
        "--n-bit", type=int, default=4
    )
    parser.add_argument(
        "--group-size", type=int, default=128
    )
    parser.add_argument(
        "--init-method",
        choices=["quantile", "kmeans"],
        default="kmeans",
    )
    parser.add_argument(
        "--max-iters", type=int, default=50
    )
    parser.add_argument(
        "--tol", type=float, default=1e-5
    )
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
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--calib-files",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--calib-sampling",
        choices=["concat", "document"],
        default="concat",
    )
    parser.add_argument(
        "--nsamples", type=int, default=32
    )
    parser.add_argument(
        "--calib-seqlen",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--batch-size", type=int, default=1
    )
    parser.add_argument(
        "--epochs", type=int, default=5
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--eval-files",
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--sampling",
        choices=["concat", "document"],
        default="concat",
    )
    parser.add_argument(
        "--eval-nsamples",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--seqlen", type=int, default=2048
    )
    parser.add_argument(
        "--stride", type=int, default=None
    )
    parser.add_argument(
        "--include-tail",
        action="store_true",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--text-column",
        default="text",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(ROOT / "cache" / "datasets"),
    )

    parser.add_argument(
        "--device", default="cuda:0"
    )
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
    parser.add_argument(
        "--cpu-threads", type=int, default=4
    )
    parser.add_argument(
        "--seed", type=int, default=0
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
    )
    parser.add_argument(
        "--codebook-reference",
        default=None,
    )
    parser.add_argument(
        "--results-root",
        default=str(
            ROOT
            / "results"
            / "ours"
            / "codebook_clipping"
        ),
    )
    parser.add_argument(
        "--run-name", default=None
    )

    return parser.parse_args()


def _validate(args):
    for key in (
        "max_iters",
        "max_samples",
        "chunk_size",
        "nsamples",
        "calib_seqlen",
        "batch_size",
        "eval_nsamples",
        "seqlen",
        "cpu_threads",
    ):
        if getattr(args, key) <= 0:
            raise ValueError(
                f"{key} 必须大于 0。"
            )

    if args.epochs < 0:
        raise ValueError(
            "epochs 必须大于或等于 0。"
        )

    if not 1 <= args.n_bit <= 8:
        raise ValueError(
            "n-bit 必须是 1~8。"
        )

    if (
        args.group_size != -1
        and args.group_size <= 0
    ):
        raise ValueError(
            "group-size 必须是正整数或 -1。"
        )

    for key in (
        "learning_rate",
        "max_grad_norm",
    ):
        value = getattr(args, key)

        if (
            not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(
                f"{key} 必须是有限正数。"
            )

    if (
        not math.isfinite(args.tol)
        or args.tol < 0
    ):
        raise ValueError(
            "tol 必须是有限非负数。"
        )

    if not 0 < args.min_ratio < 1:
        raise ValueError(
            "min-ratio 必须在 (0, 1) 内。"
        )

    if args.stride is not None:
        if not 1 <= args.stride <= args.seqlen:
            raise ValueError(
                "stride 必须在 [1, seqlen] 内。"
            )

    if (
        args.max_windows is not None
        and args.max_windows <= 0
    ):
        raise ValueError(
            "max-windows 必须大于 0。"
        )


def main():
    args = _parse_args()
    _validate(args)

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device)

    if device.type not in ("cpu", "cuda"):
        raise ValueError(
            "当前仅支持 CPU/CUDA。"
        )

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA 不可用。"
            )
        torch.cuda.set_device(device)
        torch.cuda.get_device_properties(
            device
        )

    source = Path(args.model).expanduser()

    if not source.is_dir():
        source = (
            Path(args.models_root).expanduser()
            / args.model
        )

    source = source.resolve()

    if not (source / "config.json").is_file():
        raise FileNotFoundError(
            "未找到本地模型配置："
            f"{source / 'config.json'}"
        )

    dtype = _resolve_dtype(
        source,
        args.dtype,
    )

    tag = args.run_name or (
        f"w{args.n_bit}-g{args.group_size}"
        f"-{args.init_method}"
        f"-e{args.epochs}"
        f"-lr{args.learning_rate:g}"
        f"-n{args.nsamples}"
        f"-l{args.calib_seqlen}"
        f"-seed{args.seed}"
    )

    if (
        tag in (".", "..")
        or Path(tag).name != tag
    ):
        raise ValueError(
            "run-name 必须是单个目录名称。"
        )

    results_dir = (
        Path(args.results_root)
        .expanduser()
        .resolve()
        / source.name
        / tag
    )

    if results_dir.exists() and (
        not results_dir.is_dir()
        or any(results_dir.iterdir())
    ):
        raise FileExistsError(
            f"结果目录非空：{results_dir}；"
            "请使用新的 --run-name。"
        )

    (
        calib_ids,
        eval_ids,
        calibration,
        evaluation,
    ) = _prepare_data(source, args)

    reference = _load_reference(
        args.codebook_reference,
        source,
        dtype,
        args,
        evaluation,
    )

    quantization = {
        "n_bits": args.n_bit,
        "group_size": args.group_size,
        "init_method": args.init_method,
        "max_iters": args.max_iters,
        "tol": args.tol,
        "max_samples": args.max_samples,
        "chunk_size": args.chunk_size,
        "min_ratio": args.min_ratio,
    }

    config = {
        "experiment": "codebook_clipping",
        "source_model": str(source),
        "dtype": dtype,
        "torch_version": str(
            torch.__version__
        ),
        "transformers_version": (
            transformers.__version__
        ),
        "normalization": "per_group_absmax",
        "codebook_sharing": "per_linear",
        "quantization": quantization,
        "calibration": calibration,
        "evaluation": evaluation,
        "codebook_reference": reference,
        "arguments": vars(args),
        "checkpoint_saved": False,
    }

    if device.type == "cuda":
        config["gpu_name"] = (
            torch.cuda.get_device_name(device)
        )

    _write_json(
        results_dir / "config.json",
        config,
    )

    summary = {
        **config,
        "results": {},
    }

    print(
        f"结果目录：{results_dir}",
        flush=True,
    )

    if not args.skip_baseline:
        print(
            "\n评测原始模型...",
            flush=True,
        )

        model = _load_original(
            source, dtype, args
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

            _write_json(
                results_dir / "baseline.json",
                baseline,
            )

            summary["results"]["baseline"] = (
                baseline
            )
        finally:
            del model
            _cleanup(device)

    # 使用新加载的浮点模型进行校准。
    # 学习过程保持正常的梯度环境。
    model = _load_original(
        source, dtype, args
    )

    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(
                device
            )

        model, calibration_report = (
            calibrate_model(
                model,
                calib_ids,
                device=device,
                batch_size=args.batch_size,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                max_grad_norm=args.max_grad_norm,
                seed=args.seed,
                quantization_kwargs=quantization,
            )
        )

        if device.type == "cuda":
            calibration_report[
                "peak_gpu_allocated_gib"
            ] = (
                torch.cuda.max_memory_allocated(
                    device
                ) / 1024**3
            )

        _write_json(
            results_dir / "calibration.json",
            calibration_report,
        )

        print(
            "\n评测码本 + 可学习裁剪模型...",
            flush=True,
        )

        metrics = _evaluate(
            model,
            eval_ids,
            args,
            device,
        )

        metrics.update({
            "method": (
                "codebook_learnable_clipping"
            ),
            "source_model": str(source),
            "n_bit": args.n_bit,
            "group_size": args.group_size,
            "init_method": args.init_method,
            "storage": "dequantized_float",
            "packed": False,
            "checkpoint_saved": False,
            "quantized_linear_layers": (
                calibration_report[
                    "quantized_linear_layers"
                ]
            ),
            "calibration_seconds": (
                calibration_report[
                    "calibration_seconds"
                ]
            ),
            "evaluation": evaluation,
        })

        if "baseline" in summary["results"]:
            metrics["ppl_increase"] = (
                metrics["ppl"]
                - summary["results"]["baseline"]["ppl"]
            )

        if reference is not None:
            metrics["codebook_reference_ppl"] = (
                reference["ppl"]
            )
            metrics[
                "ppl_reduction_vs_codebook"
            ] = (
                reference["ppl"]
                - metrics["ppl"]
            )

        _write_json(
            results_dir / "metrics.json",
            metrics,
        )

        summary["results"][
            "codebook_clipping"
        ] = metrics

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
        "\n全部完成："
        f"{results_dir / 'summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()