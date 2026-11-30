"""指定 Llama block：输入 Hessian 对角项 × 逐样本绝对任务梯度。"""

import argparse
import gc
import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def calibration_samples(tokenizer, args):
    files = []
    for pattern in args.calib_files:
        matches = sorted(glob.glob(str(Path(pattern).expanduser())))
        if not matches:
            raise FileNotFoundError(f"校准文件没有匹配项: {pattern}")
        files.extend(matches)
    files = sorted(set(str(Path(path).resolve()) for path in files))
    if any(Path(path).suffix != ".parquet" for path in files):
        raise ValueError("本脚本的校准文件使用本地 parquet。")
    dataset = load_dataset(
        "parquet", data_files={"calib": files},
        split="calib", cache_dir=args.cache_dir,
    )
    if args.text_column not in dataset.column_names:
        raise KeyError(f"没有文本列: {args.text_column}")

    # 打乱文本行，再拼接为等长窗口；每个窗口作为一个梯度样本。
    dataset = dataset.shuffle(seed=args.seed)
    bos = tokenizer.bos_token_id
    prefix = [] if bos is None else [bos]
    payload_length = args.seqlen - len(prefix)
    buffer, windows = [], []
    for row in dataset:
        text = row[args.text_column]
        if not isinstance(text, str) or not text.strip():
            continue
        buffer.extend(tokenizer.encode(text + "\n\n", add_special_tokens=False))
        while len(buffer) >= payload_length and len(windows) < args.nsamples:
            windows.append(prefix + buffer[:payload_length])
            del buffer[:payload_length]
        if len(windows) == args.nsamples:
            break
    if len(windows) != args.nsamples:
        raise ValueError("校准文本不足以生成指定数量的等长窗口。")
    samples = torch.tensor(windows, dtype=torch.long)
    return samples, {
        "files": files,
        "sampling": "seeded row shuffle, concatenate, non-overlapping windows",
        "bos_token_id": bos,
        "shape": list(samples.shape),
        "input_ids_sha256": hashlib.sha256(
            samples.numpy().tobytes()
        ).hexdigest(),
    }


def select_linears(model, block_index):
    blocks = model.model.layers
    if not 0 <= block_index < len(blocks):
        raise ValueError(
            f"block-index={block_index} 超出范围，可选 0 到 {len(blocks) - 1}。"
        )
    prefix = f"model.layers.{block_index}."
    layers = {
        prefix + name: module
        for name, module in blocks[block_index].named_modules()
        if isinstance(module, nn.Linear)
    }
    expected = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    }
    if {name.removeprefix(prefix) for name in layers} != expected:
        raise ValueError(
            f"block {block_index} 的 Linear 列表不符合预期: {list(layers)}"
        )
    return layers


def collect_statistics(args, samples):
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用。")
        index = 0 if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError("device 超出可见 GPU 范围，请检查 CUDA_VISIBLE_DEVICES。")
        torch.cuda.set_device(index)
        torch.backends.cuda.matmul.allow_tf32 = False

    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True,
        dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    model.config.use_cache = False
    model.requires_grad_(False)
    if model.config.model_type != "llama":
        raise ValueError("这个接口面向 Llama 模型。")

    layers = select_linears(model, args.block_index)

    stats = {}
    handles = []
    for name, layer in layers.items():
        layer.weight.requires_grad_(True)
        stats[name] = {
            "shape": list(layer.weight.shape),
            "abs_grad_sum": torch.zeros(layer.weight.shape, dtype=torch.float32),
            "input_square_sum": torch.zeros(layer.in_features, dtype=torch.float64),
            "input_count": 0,
            "calls": 0,
        }

    def make_hook(name):
        def hook(module, inputs):
            with torch.no_grad():
                values = inputs[0].detach().reshape(-1, module.in_features).float()
                summed = values.square().sum(dim=0, dtype=torch.float64).cpu()
                stats[name]["input_square_sum"].add_(summed)
                stats[name]["input_count"] += values.shape[0]
                stats[name]["calls"] += 1
        return hook

    for name, layer in layers.items():
        handles.append(layer.register_forward_pre_hook(make_hook(name)))
    parameters = tuple(layer.weight for layer in layers.values())
    print(f"分析 block {args.block_index} 的 {len(layers)} 个 Linear:",
          *layers.keys(), sep="\n", flush=True)

    try:
        # 一条序列一次求导，不能对整个 batch 的平均梯度取绝对值。
        for index in range(samples.shape[0]):
            ids = samples[index:index + 1].to(device)
            with torch.enable_grad():
                outputs = model(
                    input_ids=ids, attention_mask=torch.ones_like(ids),
                    labels=ids, use_cache=False,
                )
                loss = outputs.loss
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"第 {index + 1} 个样本的交叉熵不是有限值。")
                grads = torch.autograd.grad(
                    loss, parameters, create_graph=False,
                    retain_graph=False, allow_unused=False,
                )
            for name, grad in zip(layers, grads):
                if not torch.isfinite(grad).all().item():
                    raise RuntimeError(f"梯度出现 NaN/Inf: {name}")
                stats[name]["abs_grad_sum"].add_(
                    grad.detach().float().abs().cpu()
                )
            print(
                f"[{index + 1}/{samples.shape[0]}] 校准交叉熵={loss.item():.6f}",
                flush=True,
            )
            del grads, grad, outputs, loss, ids
    finally:
        for handle in handles:
            handle.remove()

    # 再次确认没有因为重复前向而重复统计激活。
    for name, item in stats.items():
        if item["calls"] != samples.shape[0]:
            raise RuntimeError(f"Linear 前向调用次数异常: {name}")
        if not torch.isfinite(item["input_square_sum"]).all().item():
            raise RuntimeError(f"输入平方统计出现 NaN/Inf: {name}")
        item["num_gradient_samples"] = int(samples.shape[0])

    # 先释放整个模型和 GPU 引用，然后在 CPU 上统计、画图。
    del parameters, layer, layers, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stats


def high_membership(scores, fraction):
    """分数并列时均匀计入，不用索引顺序人为制造行列条带。"""
    flat = scores.ravel()
    count = max(1, math.ceil(flat.size * fraction))
    threshold = float(np.partition(flat, flat.size - count)[flat.size - count])
    strict, equal = scores > threshold, scores == threshold
    above, ties = int(strict.sum()), int(equal.sum())
    tie_share = (count - above) / ties
    membership = strict.astype(np.float32)
    membership[equal] = tie_share
    return membership, {
        "target_high_count": count, "threshold": threshold,
        "strictly_above_count": above, "threshold_tie_count": ties,
        "threshold_tie_share": tie_share,
    }


def pool_matrix(values, max_pixels):
    rows, cols = values.shape
    re = np.linspace(0, rows, min(rows, max_pixels) + 1, dtype=int)
    ce = np.linspace(0, cols, min(cols, max_pixels) + 1, dtype=int)
    sums = np.add.reduceat(values, re[:-1], axis=0, dtype=np.float64)
    sums = np.add.reduceat(sums, ce[:-1], axis=1, dtype=np.float64)
    return sums / np.outer(np.diff(re), np.diff(ce)), re, ce


def effective_fraction(masses):
    probabilities = masses / masses.sum()
    probabilities = probabilities[probabilities > 0]
    return float(
        np.exp(-(probabilities * np.log(probabilities)).sum()) / masses.size
    )


def coverage_curve(rank_scores, masses, budgets):
    """相同分数的分配单元，报告等概率选择时的平均覆盖率。"""
    order = np.argsort(-rank_scores, kind="stable")
    ordered = rank_scores[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    sizes = np.diff(np.r_[starts, order.size])
    edge_count = np.r_[0, np.cumsum(sizes)]
    edge_mass = np.r_[0.0, np.cumsum(np.add.reduceat(masses[order], starts))]
    count = np.floor(budgets * order.size).astype(np.int64)
    count = np.clip(count, 0, order.size)
    coverage = np.interp(count, edge_count, edge_mass) / masses.sum()
    return count / order.size, np.clip(coverage, 0, 1)


def analyze_scores(scores, args):
    if not np.isfinite(scores).all() or (scores < 0).any() or scores.max() <= 0:
        raise ValueError("分数包含无效值或全部为零，请检查梯度统计。")
    membership, threshold_info = high_membership(scores, args.top_fraction)
    rows, cols = scores.shape
    row_sum = scores.sum(axis=1, dtype=np.float64)
    col_sum = scores.sum(axis=0, dtype=np.float64)
    row_high = membership.sum(axis=1, dtype=np.float64)
    col_high = membership.sum(axis=0, dtype=np.float64)
    budgets = np.unique(np.r_[np.linspace(0, 1, 101), args.budget])
    point = int(np.flatnonzero(budgets == args.budget)[0])
    layouts = {}
    for label, height, width in (
        ("row", 1, cols),
        ("column", rows, 1),
        ("row_group_16", 1, 16),
        ("column_group_16", 16, 1),
    ):
        if rows % height or cols % width:
            raise ValueError(f"{label} 无法整除矩阵形状 {scores.shape}")
        shape = (rows // height, height, cols // width, width)
        unit_scores = scores.reshape(shape).sum(
            axis=(1, 3), dtype=np.float64
        ).ravel()
        unit_high = membership.reshape(shape).sum(
            axis=(1, 3), dtype=np.float64
        ).ravel()
        actual, covered = coverage_curve(unit_scores, unit_high, budgets)
        _, score_mass = coverage_curve(unit_scores, unit_scores, budgets)
        layouts[label] = {
            "unit_shape": [height, width],
            "unit_count": int(unit_scores.size),
            "weights_per_unit": height * width,
            "actual_weight_fractions": actual.tolist(),
            "high_score_coverage": covered.tolist(),
            "score_mass_coverage": score_mass.tolist(),
            "at_budget": {
                "actual_weight_fraction": float(actual[point]),
                "high_score_coverage": float(covered[point]),
                "score_mass_coverage": float(score_mass[point]),
            },
        }

    total = float(row_sum.sum())
    report = {
        "shape": [rows, cols],
        "top_fraction": args.top_fraction,
        **threshold_info,
        "score_statistics": {
            "min": float(scores.min()), "max": float(scores.max()),
            "mean": float(total / scores.size),
            "zero_fraction": float(np.count_nonzero(scores == 0) / scores.size),
            "percentiles": dict(zip(
                ("0", "50", "90", "99", "99.9", "100"),
                np.percentile(scores, [0, 50, 90, 99, 99.9, 100]).tolist(),
            )),
        },
        "row_statistics": {
            "mean_score": (row_sum / cols).tolist(),
            "fraction_of_total_score": (row_sum / total).tolist(),
            "high_score_density": (row_high / cols).tolist(),
        },
        "column_statistics": {
            "mean_score": (col_sum / rows).tolist(),
            "fraction_of_total_score": (col_sum / total).tolist(),
            "high_score_density": (col_high / rows).tolist(),
        },
        "effective_row_fraction": effective_fraction(row_high),
        "effective_column_fraction": effective_fraction(col_high),
        "requested_budget": args.budget,
        "budgets": budgets.tolist(),
        "selection_rule": "descending sum of element scores within a unit",
        "allocation_tie_policy": "expected coverage over equally scored units",
        "layouts": layouts,
    }
    return report, membership


def plot_layer(name, scores, membership, report, args, directory):
    fig, axes = plt.subplots(3, 3, figsize=(18, 13), constrained_layout=True)
    fig.suptitle(
        f"{name}\nScore = input second moment * mean absolute CE weight gradient",
        fontsize=13,
    )
    mean = report["score_statistics"]["mean"]
    pooled, re, ce = pool_matrix(scores, args.max_pixels)
    density, _, _ = pool_matrix(membership, args.max_pixels)
    for ax, data, title in (
        (axes[0, 0], np.log10(1 + pooled / mean),
         "Mean score: log10(1 + local mean / matrix mean)"),
        (axes[0, 2], density * 100, "Top-score density (%)"),
    ):
        mesh = ax.pcolormesh(
            ce, re, data, shading="flat", cmap="magma", rasterized=True,
        )
        ax.invert_yaxis()
        ax.set(xlabel="Input channel (column)", ylabel="Output channel (row)",
               title=title)
        fig.colorbar(mesh, ax=ax)

    positive = scores[scores > 0]
    axes[0, 1].hist(np.log10(positive), bins=80)
    axes[0, 1].set(
        xlabel="log10(score), positive values only",
        ylabel="Number of weights", title="Element score distribution",
    )
    axes[0, 1].text(
        0.03, 0.95,
        f"Zero fraction: {report['score_statistics']['zero_fraction']:.3%}",
        transform=axes[0, 1].transAxes, va="top",
    )
    for column, key, axis_name in (
        (0, "row_statistics", "Output channel (row)"),
        (1, "column_statistics", "Input channel (column)"),
    ):
        item = report[key]
        axes[1, column].plot(np.array(item["mean_score"]) / mean, lw=0.8)
        axes[1, column].set(
            xlabel=axis_name, ylabel="Mean score / matrix mean",
            title=f"Mean score per {'row' if column == 0 else 'column'}",
        )
        axes[2, column].plot(np.array(item["high_score_density"]) * 100, lw=0.8)
        axes[2, column].set(
            xlabel=axis_name, ylabel="Top-score density (%)",
            title=f"Top-score density per {'row' if column == 0 else 'column'}",
        )

    labels, coverages = [], []
    for label, result in report["layouts"].items():
        axes[1, 2].plot(
            np.array(result["actual_weight_fractions"]) * 100,
            np.array(result["high_score_coverage"]) * 100, label=label,
        )
        labels.append(label)
        coverages.append(result["at_budget"]["high_score_coverage"] * 100)
    axes[1, 2].set(
        xlim=(0, min(100, max(30, args.budget * 120))), ylim=(0, 101),
        xlabel="Weights assigned high precision (%)",
        ylabel="Top-score weights covered (%)", title="Coverage curves",
    )
    axes[1, 2].legend(fontsize=8)
    axes[2, 2].barh(labels, coverages)
    axes[2, 2].set(
        xlim=(0, 101), xlabel="Top-score weights covered (%)",
        title=f"High-precision weight budget = {args.budget:.1%}",
    )
    for index, value in enumerate(coverages):
        axes[2, 2].text(min(value + 1, 94), index, f"{value:.1f}%", va="center")

    stem = name.removesuffix(".weight")
    fig.savefig(directory / f"{stem}.png", dpi=160)
    fig.savefig(directory / f"{stem}.pdf")
    plt.close(fig)


def plot_summary(summary, args, output):
    items = summary["layers"]
    prefix = f"model.layers.{summary['block_index']}."
    labels = list(items[0]["coverage_at_budget"])
    x = np.arange(len(items))
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    for index, label in enumerate(labels):
        values = [
            item["coverage_at_budget"][label]["high_score_coverage"] * 100
            for item in items
        ]
        ax.bar(x + (index - 1.5) * 0.2, values, width=0.2, label=label)
    ax.set_xticks(x, [
        item["weight_name"].removeprefix(prefix).removesuffix(".weight")
        for item in items
    ], rotation=20, ha="right")
    ax.set(
        ylim=(0, 101), ylabel="Top-score weights covered (%)",
        title=(f"Block {summary['block_index']}: top {args.top_fraction:.1%}, "
               f"budget {args.budget:.1%}"),
    )
    ax.legend()
    fig.savefig(output / "coverage_summary.png", dpi=180)
    fig.savefig(output / "coverage_summary.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--block-index", type=int, required=True,
                        help="必填，block 编号从 0 开始；0 表示第一个 block。")
    parser.add_argument("--calib-files", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--nsamples", type=int, default=32)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--top-fraction", type=float, default=0.01)
    parser.add_argument("--budget", type=float, default=0.10)
    parser.add_argument("--max-pixels", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.nsamples < 1 or args.seqlen < 3:
        parser.error("nsamples 必须为正整数，seqlen 至少为 3。")
    if min(args.max_pixels, args.cpu_threads) < 1:
        parser.error("max-pixels 和 cpu-threads 必须为正整数。")
    if not (0 < args.top_fraction <= 1 and 0 < args.budget <= 1):
        parser.error("top-fraction 和 budget 必须位于 (0, 1]。")
    args.model = str(Path(args.model).expanduser().resolve())
    if not (Path(args.model) / "config.json").is_file():
        parser.error("model 应为包含 config.json 的本地原始模型文件夹。")
    model_config = json.loads(
        (Path(args.model) / "config.json").read_text(encoding="utf-8")
    )
    if model_config.get("model_type") != "llama":
        parser.error("这个接口面向 Llama 模型。")
    depth = int(model_config["num_hidden_layers"])
    if not 0 <= args.block_index < depth:
        parser.error(f"block-index 必须位于 0 到 {depth - 1}。")
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("输出目录非空或不是文件夹，请更换 output-dir。")
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "layers").mkdir(exist_ok=True)

    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    write_json(output / "config.json", {
        **vars(args), "gradient_batch_size": 1,
        "formula": "mean_token(x_j^2) * mean_sample(abs(dCE/dW_ij))",
        "loss": "mean next-token cross entropy per fixed-length sequence",
        "input_moment_positions": "all input positions, including BOS",
        "weight_updates": False, "quantization": False,
        "gradient_accumulator_dtype": "float32",
        "input_square_accumulator_dtype": "float64",
        "torch_version": torch.__version__,
    })
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, use_fast=True,
    )
    samples, calibration = calibration_samples(tokenizer, args)
    write_json(output / "calibration.json", calibration)
    print(f"校准张量: {tuple(samples.shape)}，开始前向和求梯度。", flush=True)
    stats = collect_statistics(args, samples)
    del tokenizer, samples
    gc.collect()

    summary = {
        "model": args.model, "block_index": args.block_index,
        "method": "input_hessian_diag_times_mean_abs_ce_weight_gradient",
        "top_fraction": args.top_fraction, "requested_budget": args.budget,
        "layers": [],
    }
    for name in list(stats):
        item = stats.pop(name)
        h = (item["input_square_sum"] / item["input_count"]).float()
        # 原位使用累计梯度的 CPU 缓冲，避免再保留一份完整分数矩阵。
        score_tensor = item["abs_grad_sum"]
        score_tensor.div_(item["num_gradient_samples"])
        score_tensor.mul_(h.unsqueeze(0))
        scores = score_tensor.numpy()
        print(f"统计并画图: {name}.weight {scores.shape}", flush=True)
        report, membership = analyze_scores(scores, args)
        report.update({
            "weight_name": name + ".weight",
            "block_index": args.block_index,
            "num_gradient_samples": item["num_gradient_samples"],
            "num_input_tokens": item["input_count"],
            "input_hessian_diag": h.tolist(),
        })
        write_json(output / "layers" / f"{name}.json", report)
        plot_layer(
            name + ".weight", scores, membership, report, args, output / "figures"
        )
        summary["layers"].append({
            "weight_name": name + ".weight", "shape": report["shape"],
            "score_statistics": report["score_statistics"],
            "effective_row_fraction": report["effective_row_fraction"],
            "effective_column_fraction": report["effective_column_fraction"],
            "coverage_at_budget": {
                key: value["at_budget"] for key, value in report["layouts"].items()
            },
        })
        write_json(output / "summary.json", summary)
        del item, score_tensor, scores, h, report, membership
        gc.collect()
    plot_summary(summary, args, output)
    print(f"完成，block {args.block_index} 共 {len(summary['layers'])} 个 Linear: {output}",
          flush=True)


if __name__ == "__main__":
    main()

