"""RTN prepare：从原始模型量化权重，保存标准 HF 模拟量化模型。"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig

from quantization.uniform import (
    quantize_uniform,
    dequantize_uniform,
)
from utils.model_utils import (
    load_model_and_tokenizer,
    iter_quantizable_linears,
)


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(
        description="RTN 模拟量化准备"
    )

    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--models-root",
        default=str(ROOT / "models"),
    )
    parser.add_argument("--n-bit", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=128)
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
    parser.add_argument("--output-dir", required=True)

    return parser.parse_args()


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

    # 项目加载函数接受 dtype 名称字符串。
    name = str(dtype).removeprefix("torch.")

    if name not in ("float16", "bfloat16", "float32"):
        raise ValueError(
            f"不支持模型配置中的 dtype：{dtype}"
        )

    return name


@torch.no_grad()
def prepare_rtn(
    model,
    *,
    n_bits,
    group_size,
    device,
):
    model.to("cpu")
    model.eval()
    model.config.use_cache = False
    model.requires_grad_(False)

    linears = list(iter_quantizable_linears(model))

    if not linears:
        raise ValueError("没有找到待量化的 Linear。")

    for name, linear in linears:
        size = (
            linear.in_features
            if group_size == -1
            else group_size
        )

        assert linear.in_features % size == 0, (
            f"{name}: in_features={linear.in_features} "
            f"不能被 group_size={size} 整除。"
        )

    records = []

    for index, (name, linear) in enumerate(linears):
        # 每次只把当前 Linear 的权重放到计算设备。
        weight = linear.weight.detach().to(device)

        # 保留项目已有的 RTN 量化定义。
        state = quantize_uniform(
            weight,
            n_bits=n_bits,
            group_size=group_size,
        )

        reconstructed = dequantize_uniform(state).to(
            dtype=linear.weight.dtype
        )

        if reconstructed.shape != linear.weight.shape:
            raise ValueError(
                f"{name} 的重构权重形状不正确。"
            )

        if not torch.isfinite(reconstructed).all().item():
            raise ValueError(
                f"{name} 的重构权重包含 NaN 或 inf。"
            )

        # 写回浮点重构值，保持标准 nn.Linear 结构。
        linear.weight.copy_(reconstructed)

        records.append({
            "name": name,
            "shape": list(linear.weight.shape),
            "dtype": str(linear.weight.dtype),
            "n_weights": linear.weight.numel(),
        })

        print(
            f"[{index + 1}/{len(linears)}] {name} | "
            f"{tuple(linear.weight.shape)} | W{n_bits}",
            flush=True,
        )

        del weight, state, reconstructed

    return records


def main():
    args = parse_args()

    if args.cpu_threads <= 0:
        raise ValueError("cpu_threads 必须大于 0。")

    if not 1 <= args.n_bit <= 8:
        raise ValueError("n-bit 必须为 1～8。")

    if args.group_size != -1 and args.group_size <= 0:
        raise ValueError(
            "group-size 必须为 -1 或正整数。"
        )

    torch.set_num_threads(args.cpu_threads)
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

    output = (
        Path(args.output_dir)
        .expanduser()
        .resolve()
    )

    if output.exists() and (
        not output.is_dir()
        or any(output.iterdir())
    ):
        raise FileExistsError(
            f"输出位置非空：{output}"
        )

    dtype = _resolve_dtype(
        source,
        args.dtype,
    )

    print(
        f"加载原始模型到 CPU：{source}，dtype={dtype}",
        flush=True,
    )

    model, tokenizer = load_model_and_tokenizer(
        str(source),
        device="cpu",
        dtype=dtype,
        attn_implementation=args.attn_implementation,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    started = time.perf_counter()

    records = prepare_rtn(
        model,
        n_bits=args.n_bit,
        group_size=args.group_size,
        device=device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - started

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"保存 RTN 模拟量化模型：{output}",
        flush=True,
    )

    model.save_pretrained(
        str(output),
        safe_serialization=True,
        max_shard_size="2GB",
    )
    tokenizer.save_pretrained(str(output))

    metadata = {
        "format": "cmcquant.rtn.fake_quant.v1",
        "method": "rtn",
        "source_model": str(source),
        "n_bit": args.n_bit,
        "group_size": args.group_size,
        "model_dtype": dtype,
        "storage": "dequantized_float",
        "packed": False,
        "quantized_linear_layers": len(records),
        "quantized_weights": sum(
            item["n_weights"]
            for item in records
        ),
        "quantization_seconds": elapsed,
        "layers": records,
        "arguments": vars(args),
        "torch_version": str(torch.__version__),
        "transformers_version": transformers.__version__,
    }

    with (output / "rtn_run.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            ensure_ascii=False,
            indent=2,
        )

    del model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"完成：{output}",
        flush=True,
    )


if __name__ == "__main__":
    main()