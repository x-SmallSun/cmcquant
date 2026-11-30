"""加载原模型或 AWQ 模拟量化模型，运行前向并计算 PPL。"""

import argparse
import json
import time
from pathlib import Path

import torch
import transformers

from utils.model_utils import load_model_and_tokenizer
from utils.data_utils import (
    load_local_text_dataset,
    tokenize_text_stream,
    sample_token_windows,
)
from utils.eval_utils import evaluate_ppl


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(
        description="模型前向与 PPL 评测"
    )

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--models-root",
        default=str(ROOT / "models"),
    )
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
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument(
        "--include-tail",
        action="store_true",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
    )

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
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
    )
    parser.add_argument("--output", required=True)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.cpu_threads <= 0:
        raise ValueError("cpu_threads 必须大于 0。")

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)

    if device.type not in ("cpu", "cuda"):
        raise ValueError("当前入口只支持 CPU/CUDA。")

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用。")

        torch.cuda.get_device_properties(device)
        torch.cuda.set_device(device)

    model_path = Path(args.model).expanduser()

    if not model_path.is_dir():
        model_path = (
            Path(args.models_root).expanduser()
            / args.model
        )

    model_path = model_path.resolve()

    print(
        f"加载模型：{model_path}",
        flush=True,
    )

    model, tokenizer = load_model_and_tokenizer(
        str(model_path),
        device=str(device),
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )

    model.eval()
    model.config.use_cache = False

    dataset = load_local_text_dataset(
        {"eval": args.eval_files},
        cache_dir=args.cache_dir,
        text_column=args.text_column,
    )

    if args.sampling == "concat":
        eval_ids = tokenize_text_stream(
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

        eval_ids = sampled["input_ids"]

    print(
        f"评测输入形状：{tuple(eval_ids.shape)}",
        flush=True,
    )
    print(
        f"实际参数精度：{next(model.parameters()).dtype}",
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()

    # 内部完成模型前向、交叉熵统计和 PPL 计算。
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

    elapsed = time.perf_counter() - started

    # 同一 Parameter 对象的重复引用只统计一次。
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )

    result.update({
        "model": str(model_path),
        "tokenizer": str(tokenizer.name_or_path),
        "device": str(device),
        "actual_parameter_dtype": str(
            next(model.parameters()).dtype
        ),
        "parameter_count": parameter_count,
        "parameter_tensor_gib": parameter_bytes / 1024**3,
        "input_shape": list(eval_ids.shape),
        "eval_files": args.eval_files,
        "sampling": args.sampling,
        "text_column": args.text_column,
        "nsamples": (
            args.nsamples
            if args.sampling == "document"
            else None
        ),
        "seed": args.seed,
        "attn_implementation": args.attn_implementation,
        "evaluation_seconds": elapsed,
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
    })

    if device.type == "cuda":
        result["gpu_name"] = torch.cuda.get_device_name(
            device
        )
        result["peak_gpu_allocated_gib"] = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

    # 只读取量化说明，不会重新应用缩放、裁剪或量化。
    metadata_path = model_path / "awq_run.json"

    if metadata_path.is_file():
        with metadata_path.open(
            "r",
            encoding="utf-8",
        ) as handle:
            prepared = json.load(handle)

        result["awq"] = {
            key: prepared.get(key)
            for key in (
                "format",
                "n_bit",
                "group_size",
                "quantized_linear_layers",
                "storage",
                "packed",
            )
        }

    output_path = (
        Path(args.output)
        .expanduser()
        .resolve()
    )
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    text = json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
    )
    output_path.write_text(
        text,
        encoding="utf-8",
    )

    print(text, flush=True)
    print(
        f"结果已保存：{output_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()