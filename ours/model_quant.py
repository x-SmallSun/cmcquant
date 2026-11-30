"""按 Transformer block 安装、管理和固化码本校准层。"""

import torch
import torch.nn as nn

from quantization.codebook_init import init_scalar_codebook
from quantization.grouping import group_weight
from ours.quant_linear import CodebookLinear
from ours.column_mixed_linear import ColumnMixedPrecisionLinear
from ours.column_mixed_model import prepare_block_for_column_mixed_precision


def _replace_submodule(root, name, replacement):
    """根据相对路径替换子模块，例如 self_attn.q_proj。"""
    if not name:
        raise ValueError(
            "请传入包含目标层的模型或 block。"
        )

    parent_name, _, child_name = name.rpartition(".")

    parent = (
        root.get_submodule(parent_name)
        if parent_name
        else root
    )

    setattr(
        parent,
        child_name,
        replacement,
    )


def iter_codebook_linears(module):
    """遍历普通码本层与整列混合精度码本层。"""
    for name, layer in module.named_modules():
        if isinstance(layer, (CodebookLinear, ColumnMixedPrecisionLinear)):
            yield name, layer


@torch.no_grad()
def prepare_block_for_calibration(
    block,
    *,
    n_bits=4,
    group_size=128,
    init_method="kmeans",
    max_iters=50,
    tol=1e-5,
    max_samples=262144,
    seed=0,
    start_index=0,
    chunk_size=65536,
    min_ratio=1e-4,
    init_device=None,
    show_progress=True,
    column_scores=None,
    bit_ratios=None,
    target_avg_bits=None,
    codebook_weighting="none",
    codebook_rows=-1,
    codebook_init_weighting=None,
):
    """
    原地替换单个 Transformer block 内的普通 Linear。

    调用前，应先缓存该浮点 block 的校准输入和参考输出。

    block:
        单个 decoder block。

    init_device:
        初始化码本的设备。
        None 表示沿用各原始权重的设备。
        包装后的层仍保留在原始权重所在的设备。

    start_index:
        当前 block 的首个 Linear 在全模型中的序号，
        从 0 开始。

        每层种子：
            seed + start_index + 层内序号

    返回：
        以层名为键的初始化统计字典，可写入 JSON。

    column_scores:
        None 保持原来的统一位宽流程。
        若传 {相对层名: 列分数 Tensor}，使用整列混合精度；
        bit_ratios/target_avg_bits 控制位宽配额，此时不使用 n_bits。
        分数须在原始浮点模型上提前计算，不能在量化后更新。
    """
    if column_scores is not None:
        return prepare_block_for_column_mixed_precision(
            block, column_scores,
            bit_ratios=bit_ratios, target_avg_bits=target_avg_bits,
            group_size=group_size, init_method=init_method, max_iters=max_iters,
            tol=tol, max_samples=max_samples, seed=seed, start_index=start_index,
            chunk_size=chunk_size, min_ratio=min_ratio, init_device=init_device,
            show_progress=show_progress,
            codebook_weighting=codebook_weighting,
            codebook_rows=codebook_rows,
            codebook_init_weighting=codebook_init_weighting,
        )
    if codebook_weighting != "none":
        raise ValueError("score 加权码本需要提供 column_scores；统一位宽可传单一位宽的列分配。")
    if codebook_init_weighting not in (None, "none"):
        raise ValueError("加权初始化需要提供column_scores；统一位宽可传单一位宽的列分配。")
    if codebook_rows != -1:
        raise ValueError("分行码本使用 column_scores 路径；统一位宽可传单一位宽的列分配。")
    if bit_ratios is not None or target_avg_bits is not None:
        raise ValueError("混合精度需要同时提供 column_scores。")

    if not isinstance(block, nn.Module):
        raise TypeError("block 必须是 nn.Module。")

    if any(
        True
        for _ in iter_codebook_linears(block)
    ):
        raise ValueError(
            "该 block 已包含 CodebookLinear，"
            "请勿重复准备。"
        )

    if (
        not isinstance(n_bits, int)
        or not 1 <= n_bits <= 8
    ):
        raise ValueError(
            "n_bits 必须是 1~8 的整数。"
        )

    if not isinstance(group_size, int):
        raise TypeError(
            "group_size 必须是整数。"
        )

    if group_size != -1 and group_size <= 0:
        raise ValueError(
            "group_size 必须为正整数或 -1。"
        )

    if init_method not in ("quantile", "kmeans"):
        raise ValueError(
            "init_method 必须是 quantile 或 kmeans。"
        )

    if not isinstance(seed, int):
        raise TypeError("seed 必须是整数。")

    if (
        not isinstance(start_index, int)
        or start_index < 0
    ):
        raise ValueError(
            "start_index 必须是非负整数。"
        )

    if not 0 < min_ratio < 1:
        raise ValueError(
            "min_ratio 必须在 (0, 1) 内。"
        )

    # 先取得快照，避免边遍历边替换模块。
    targets = [
        (name, layer)
        for name, layer in block.named_modules()
        if name and isinstance(layer, nn.Linear)
    ]

    if not targets:
        raise ValueError(
            "当前 block 内没有找到普通 nn.Linear。"
        )

    # 开始替换前，统一检查分组约束。
    for name, linear in targets:
        size = (
            linear.in_features
            if group_size == -1
            else group_size
        )

        assert linear.in_features % size == 0, (
            f"{name}: 输入维度 {linear.in_features} "
            f"必须能被 group_size={size} 整除。"
        )

    # 顺序很重要：
    # 先冻结原参数，再创建带可学习裁剪参数的新层。
    block.requires_grad_(False)
    block.eval()

    report = {}

    for index, (name, linear) in enumerate(targets):
        layer_seed = seed + start_index + index

        fit_device = (
            linear.weight.device
            if init_device is None
            else torch.device(init_device)
        )

        weight_fp32 = linear.weight.detach().to(
            device=fit_device,
            dtype=torch.float32,
        )

        groups, _ = group_weight(
            weight_fp32,
            group_size,
        )

        # 与之前 codebook_only 实验保持相同的归一化方式。
        scales = groups.abs().amax(
            dim=-1,
            keepdim=True,
        )

        divisors = torch.where(
            scales > 0,
            scales,
            torch.ones_like(scales),
        )

        normalized = groups / divisors

        codebook, init_info = init_scalar_codebook(
            normalized,
            n_bits=n_bits,
            method=init_method,
            max_iters=max_iters,
            tol=tol,
            max_samples=max_samples,
            seed=layer_seed,
            chunk_size=chunk_size,
            return_info=True,
        )

        del weight_fp32
        del groups, scales, divisors, normalized

        replacement = CodebookLinear(
            linear,
            codebook,
            group_size=group_size,
            min_ratio=min_ratio,
            chunk_size=chunk_size,
        )

        _replace_submodule(
            block,
            name,
            replacement,
        )

        report[name] = {
            "weight_shape": [
                linear.out_features,
                linear.in_features,
            ],
            "n_bit": n_bits,
            "group_size": replacement.group_size,
            "seed": layer_seed,
            "initialization": init_info,
        }

        if show_progress:
            print(
                f"[{index + 1}/{len(targets)}] "
                f"{name} -> CodebookLinear, "
                f"{n_bits} bit, "
                f"group_size={replacement.group_size}",
                flush=True,
            )

    return report


def get_clipping_parameters(module):
    """收集全部裁剪参数，供优化器使用。"""
    return [
        parameter
        for _, layer in iter_codebook_linears(module)
        for parameter in layer.clipping_parameters()
        if parameter.requires_grad
    ]


@torch.no_grad()
def project_clipping_parameters_(module):
    """在 optimizer.step() 后，约束全部裁剪参数的范围。"""
    for _, layer in iter_codebook_linears(module):
        if isinstance(layer, ColumnMixedPrecisionLinear):
            layer.project_clipping_()
        else:
            layer.project_()

    return module


@torch.no_grad()
def finalize_codebook_layers_(module, *, inference_format="dense", inference_kwargs=None):
    """
    将校准层固化为普通 nn.Linear（dense）或位打包推理层（packed）。

    在裁剪学习结束后调用。

    返回：
        实际替换的层数。

    整个过程在内存中完成。
    """
    if inference_format not in ("dense", "packed"):
        raise ValueError("inference_format 应为 dense 或 packed。")
    if inference_format == "dense" and inference_kwargs:
        raise ValueError("inference_kwargs 只用于 packed 模式。")
    targets = list(
        iter_codebook_linears(module)
    )

    if any(not name for name, _ in targets):
        raise ValueError(
            "请传入包含 CodebookLinear 的模型或 block。"
            "单个包装层可直接调用 to_inference()。"
        )

    for name, layer in targets:
        if inference_format == "packed":
            from ours.inference_model import pack_calibration_layer
            inference_layer = pack_calibration_layer(layer, **(inference_kwargs or {}))
        else:
            inference_layer = layer.to_inference()

        _replace_submodule(
            module,
            name,
            inference_layer,
        )

    return len(targets)
