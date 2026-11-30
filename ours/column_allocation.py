"""整列位宽分配组件；由实验入口调用，本文件不单独执行。"""

import json
import math
from collections.abc import Mapping
from fractions import Fraction
from numbers import Integral
from pathlib import Path

import torch


DEFAULT_BIT_RATIOS = {3: 0.20, 4: 0.70, 6: 0.10}


def _check_nonnegative_tensor(value, name, allowed_dims):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} 必须是 torch.Tensor。")
    if value.ndim not in allowed_dims or value.numel() == 0:
        raise ValueError(f"{name} 的维度或大小不符合要求。")
    if not value.is_floating_point():
        raise TypeError(f"{name} 必须是浮点 Tensor。")
    if not torch.isfinite(value).all().item() or (value < 0).any().item():
        raise ValueError(f"{name} 必须为有限、非负数。")


@torch.no_grad()
def compute_column_scores(mean_abs_grad, input_second_moment):
    """
    计算 c_j = mean_i(mean_n(abs(dCE_n/dW_ij))) * mean_token(x_j^2)。

    mean_abs_grad:
        [out_features, in_features]：逐样本绝对梯度平均；
        或 [in_features]：已经进一步对输出行求平均的统计。
        不能传入有符号梯度的平均，也不能传入梯度平方统计。
    input_second_moment:
        [in_features]：该 Linear 输入的平方均值。

    返回：
        [in_features]，FP64，位于 mean_abs_grad 的设备，无计算图。
        只生成列分数向量，不生成完整的逐元素分数矩阵。
    """
    _check_nonnegative_tensor(mean_abs_grad, "mean_abs_grad", (1, 2))
    _check_nonnegative_tensor(input_second_moment, "input_second_moment", (1,))
    if mean_abs_grad.shape[-1] != input_second_moment.numel():
        raise ValueError("绝对梯度和输入二阶矩的输入通道数不一致。")

    if mean_abs_grad.ndim == 2:
        column_grad = mean_abs_grad.detach().mean(dim=0, dtype=torch.float64)
    else:
        column_grad = mean_abs_grad.detach().to(dtype=torch.float64)
    h = input_second_moment.detach().to(
        device=column_grad.device, dtype=torch.float64
    )
    scores = column_grad * h
    if not torch.isfinite(scores).all().item():
        raise ValueError("列分数出现 NaN/Inf。")
    return scores.contiguous()


def _normalized_ratios(bit_ratios):
    if not isinstance(bit_ratios, Mapping) or not bit_ratios:
        raise ValueError("bit_ratios 必须是非空映射，例如 {3: 0.2, 4: 0.7, 6: 0.1}。")
    ratios = {}
    for bit, value in bit_ratios.items():
        if isinstance(bit, bool) or not isinstance(bit, Integral) or not 1 <= bit <= 8:
            raise ValueError("当前码本候选位宽必须是 1 到 8 的整数。")
        try:
            ratio = Fraction(str(value))
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"无效的位宽比例: {bit}: {value}") from None
        if ratio < 0:
            raise ValueError("位宽比例不能为负。")
        if ratio > 0:
            ratios[int(bit)] = ratio
    total = sum(ratios.values(), Fraction(0))
    if not math.isclose(float(total), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("bit_ratios 的比例之和必须为 1。")
    return {bit: value / total for bit, value in sorted(ratios.items())}


def _aligned_counts(ncols, ratios, column_alignment, target_avg_bits=None):
    """先尽量用满索引位数预算，再最小化列比例的平方偏差。"""
    if (isinstance(column_alignment, bool)
            or not isinstance(column_alignment, Integral) or column_alignment < 1):
        raise ValueError("column_alignment 必须为正整数。")
    if ncols % column_alignment:
        raise ValueError(
            f"输入列数 {ncols} 无法被 column_alignment={column_alignment} 整除。"
        )
    bits = tuple(ratios)
    if len(bits) > 3:
        raise ValueError("当前对齐分配支持 1 到 3 种有效候选位宽。")
    target = sum(Fraction(bit) * ratio for bit, ratio in ratios.items())
    if target_avg_bits is not None:
        try:
            target = Fraction(str(target_avg_bits))
        except (ValueError, ZeroDivisionError):
            raise ValueError("target_avg_bits 必须为有限数。") from None
    if not bits[0] <= target <= bits[-1]:
        raise ValueError("目标平均位宽必须处于有效候选位宽的最小值与最大值之间。")

    units = ncols // column_alignment
    limit = (units * target.numerator) // target.denominator
    lowest = bits[0]
    if len(bits) == 1:
        plans = [(units,)]
    elif len(bits) == 2:
        high = min(units, (limit - lowest * units) // (bits[1] - lowest))
        plans = [(units - high, high)]
    else:
        # 对每个高位宽配额，选预算允许的最大中位宽配额。
        # 更小的中位宽配额必然使用更少预算，不可能优于本候选。
        max_high = min(units, (limit - lowest * units) // (bits[2] - lowest))
        plans = []
        for high in range(max_high + 1):
            remaining = limit - lowest * units - (bits[2] - lowest) * high
            middle = min(units - high, remaining // (bits[1] - lowest))
            plans.append((units - high - middle, middle, high))

    def objective(plan):
        cost = sum(bit * count for bit, count in zip(bits, plan))
        deviation = sum(
            (Fraction(count, units) - ratios[bit]) ** 2
            for bit, count in zip(bits, plan)
        )
        return (-cost, deviation, tuple(-count for count in reversed(plan)))

    chosen = min(plans, key=objective)
    return {
        bit: count * column_alignment for bit, count in zip(bits, chosen)
    }, target


def _allocate_plan(scores, bit_ratios, column_alignment=128, target_avg_bits=None):
    """CPU 上的小向量分配逻辑，返回原始列顺序的位宽列表及统计。"""
    values = [float(value) for value in scores]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("column_scores 必须是非空、有限、非负的一维向量。")
    total_score = math.fsum(values)
    if not math.isfinite(total_score) or total_score <= 0:
        raise ValueError("列分数总和必须大于 0，不能对全零分数进行重要性分配。")

    ratios = _normalized_ratios(bit_ratios)
    ncols = len(values)
    counts, budget = _aligned_counts(
        ncols, ratios, column_alignment, target_avg_bits
    )

    # 高分优先得到高位宽；同分时列索引较小者优先。
    order = sorted(range(ncols), key=lambda index: (-values[index], index))
    bits = [min(ratios)] * ncols
    offset = 0
    for bit in sorted(counts, reverse=True):
        for index in order[offset:offset + counts[bit]]:
            bits[index] = bit
        offset += counts[bit]

    actual = Fraction(sum(bits), ncols)
    if actual > budget:
        raise RuntimeError("整数列数分配超出了目标位宽预算。")

    per_bit = {}
    for bit in ratios:
        selected = [index for index, assigned in enumerate(bits) if assigned == bit]
        score_sum = math.fsum(values[index] for index in selected)
        per_bit[str(bit)] = {
            "num_columns": len(selected),
            "num_aligned_units": len(selected) // column_alignment,
            "column_fraction": len(selected) / ncols,
            "score_mass_fraction": score_sum / total_score,
            "mean_column_score": score_sum / len(selected) if selected else None,
        }
    return bits, {
        "granularity": "whole_column",
        "num_columns": ncols,
        "column_alignment": int(column_alignment),
        "num_aligned_units": ncols // column_alignment,
        "target_bit_ratios": {str(bit): float(ratio) for bit, ratio in ratios.items()},
        "target_avg_index_bits_per_weight": float(budget),
        "actual_avg_index_bits_per_weight": float(actual),
        "sum_column_bits": sum(bits),
        "tie_policy": "descending score, then ascending original column index",
        "quota_objective": (
            "maximize affordable average bitwidth; then minimize squared ratio deviation"
        ),
        "permutation_rule": "stable ascending bitwidth; original order within a tier",
        "per_bit": per_bit,
    }


@torch.no_grad()
def allocate_column_bits(
    column_scores, *, bit_ratios=None, out_features=None,
    column_alignment=128, target_avg_bits=None,
):
    """
    按一个 Linear 内部的列分数排序、分配整列位宽。

    column_scores: [in_features] 的非负浮点 Tensor。
    bit_ratios: 各位宽列数量比例，默认 3/4/6 bit 对应 20%/70%/10%。
    out_features: 可选，仅用于统计理论权重索引位数。
    column_alignment: 每种位宽的列数必须为该值的整数倍，默认 128。
    target_avg_bits: 目标平均索引位宽；默认按 bit_ratios 加权计算。
        优先选择不超过预算的最大可实现位宽，再尽量接近目标比例。

    返回：
        column_bits: CPU uint8 Tensor，[in_features]，保持原始列顺序。
        info: 可序列化的分配统计。
    本函数只生成分配方案，不量化权重，不保存文件。
    """
    _check_nonnegative_tensor(column_scores, "column_scores", (1,))
    if out_features is not None:
        if (isinstance(out_features, bool)
                or not isinstance(out_features, Integral) or out_features < 1):
            raise ValueError("out_features 必须是正整数。")

    values = column_scores.detach().to(device="cpu", dtype=torch.float64).tolist()
    plan, info = _allocate_plan(
        values, DEFAULT_BIT_RATIOS if bit_ratios is None else bit_ratios,
        column_alignment=column_alignment, target_avg_bits=target_avg_bits,
    )
    column_bits = torch.tensor(plan, dtype=torch.uint8)
    info.update({
        "column_bits_shape": [len(plan)],
        "column_bits_dtype": "torch.uint8",
        "column_tag_count": len(plan),
        "column_tag_tensor_bytes": len(plan),
        "packed": False,
    })
    if out_features is not None:
        rows = int(out_features)
        info.update({
            "out_features": rows,
            "weight_count": rows * len(plan),
            "theoretical_weight_index_bits": rows * sum(plan),
        })
    return column_bits, info


def load_column_scores(layer_json):
    """
    读取 analyze_importance 保存的单个 Linear 的 layers/*.json。
    使用 column_statistics.mean_score；不读取模型和逐元素分数。
    """
    path = Path(layer_json).expanduser().resolve()
    report = json.loads(path.read_text(encoding="utf-8"))
    shape = report["shape"]
    if (not isinstance(shape, list) or len(shape) != 2
            or any(isinstance(size, bool) or not isinstance(size, int) or size < 1
                   for size in shape)):
        raise ValueError("统计文件的 shape 应为两个正整数。")
    scores = torch.tensor(
        report["column_statistics"]["mean_score"], dtype=torch.float64
    )
    _check_nonnegative_tensor(scores, "column_scores", (1,))
    if scores.numel() != shape[1]:
        raise ValueError("列分数长度与权重矩阵的输入通道数不一致。")
    return scores, {
        "source_analysis": str(path),
        "weight_name": report["weight_name"],
        "shape": shape,
        "block_index": report.get("block_index"),
        "column_score_reduction": "mean over output rows",
    }


def allocate_from_analysis(
    layer_json, *, bit_ratios=None, column_alignment=128, target_avg_bits=None,
):
    """从已有单层统计直接得到整列位宽方案，不重新运行模型。"""
    scores, metadata = load_column_scores(layer_json)
    column_bits, info = allocate_column_bits(
        scores, bit_ratios=bit_ratios, out_features=metadata["shape"][0],
        column_alignment=column_alignment, target_avg_bits=target_avg_bits,
    )
    info.update(metadata)
    return column_bits, info

