"""连接列评分、对齐分配、重排归一化和各位宽码本；由校准入口调用。"""

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import torch
import torch.nn as nn

from quantization.codebook_init import init_scalar_codebook
from quantization.weighted_codebook import init_weighted_scalar_codebook
from quantization.codebook_rows import codebook_row_ranges, validate_codebook_rows
from ours.column_allocation import allocate_column_bits, load_column_scores
from ours.column_mixed_linear import (
    ColumnMixedPrecisionLinear,
    normalized_weight_for_codebooks,
)
from ours.quant_linear import CodebookLinear


def _linear_targets(block):
    if not isinstance(block, nn.Module):
        raise TypeError("block 必须为 nn.Module。")
    if any(isinstance(layer, (CodebookLinear, ColumnMixedPrecisionLinear))
           for layer in block.modules()):
        raise ValueError("请从尚未替换量化层的浮点 block 开始。")
    targets = [(name, layer) for name, layer in block.named_modules()
               if name and isinstance(layer, nn.Linear)]
    if not targets:
        raise ValueError("block 内没有找到普通 nn.Linear。")
    return targets


def _check_scores(targets, column_scores):
    """验证完整层集合，保留原始列顺序，并创建独立的 CPU 小向量。"""
    if not isinstance(column_scores, Mapping):
        raise TypeError("column_scores 必须为 {相对层名: 列分数 Tensor}。")
    expected = {name for name, _ in targets}
    actual = set(column_scores)
    if expected != actual:
        raise ValueError(
            f"列分数层名不匹配；缺少 {sorted(expected - actual)}，"
            f"多出 {sorted(actual - expected)}。"
        )
    result = {}
    for name, linear in targets:
        scores = column_scores[name]
        if (not isinstance(scores, torch.Tensor) or scores.ndim != 1
                or scores.numel() != linear.in_features
                or not scores.is_floating_point()):
            raise ValueError(f"{name}: 列分数应为长度 {linear.in_features} 的浮点 Tensor。")
        scores = scores.detach().to(device="cpu", dtype=torch.float64, copy=True)
        if (not torch.isfinite(scores).all().item() or (scores < 0).any().item()
                or scores.sum().item() <= 0):
            raise ValueError(f"{name}: 列分数应有限、非负且总和大于 0。")
        result[name] = scores
    return result


def load_block_column_scores(block, analysis_dir, *, block_prefix):
    """
    从 analyze_importance 的输出目录读取一个 block 的列分数。

    block_prefix 例如 model.layers.0；返回键为 self_attn.q_proj 等相对层名。
    analysis_dir 下应有 layers/model.layers.0.self_attn.q_proj.json 等文件。
    只读统计文件；不加载权重、不重新计算分数。
    """
    root = Path(analysis_dir).expanduser().resolve()
    targets = _linear_targets(block)
    scores = {}
    for name, linear in targets:
        full_name = f"{block_prefix}.{name}"
        values, metadata = load_column_scores(root / "layers" / f"{full_name}.json")
        if (metadata["weight_name"] != full_name + ".weight"
                or metadata["shape"] != list(linear.weight.shape)):
            raise ValueError(f"{full_name}: 分数文件的层名或权重形状不匹配。")
        scores[name] = values
    return _check_scores(targets, scores)


def split_model_column_scores(model, column_scores, *, block_path):
    """
    校验全模型分数并按 block 拆分。

    column_scores 的键为 model.layers.0.self_attn.q_proj 等完整层名，不带 .weight。
    必须覆盖 decoder blocks 中全部 Linear；lm_head 不在量化目标中。
    在修改任何 block 前一次性检查，防止只提供 block 0 的分数却开始全模型校准。
    """
    if not isinstance(column_scores, Mapping):
        raise TypeError("column_scores 必须是以完整层名为键的映射。")
    blocks = model.get_submodule(block_path)
    targets_by_block = [_linear_targets(block) for block in blocks]
    expected = {f"{block_path}.{index}.{name}"
                for index, targets in enumerate(targets_by_block)
                for name, _ in targets}
    actual = set(column_scores)
    if actual != expected:
        raise ValueError(
            f"全模型列分数不完整或层名错误；缺少 {sorted(expected - actual)}，"
            f"多出 {sorted(actual - expected)}。"
        )
    return [
        _check_scores(targets, {
            name: column_scores[f"{block_path}.{index}.{name}"]
            for name, _ in targets
        })
        for index, targets in enumerate(targets_by_block)
    ]


def load_model_column_scores(model, analysis_dirs, *, block_path="model.layers"):
    """
    合并各 block 的分析目录，返回 {完整层名: CPU FP64 列分数}。

    analysis_dirs 可以是单个目录或目录列表。每个目录包含 layers/*.json。
    必须提供全部 block 的统计；重复层、缺失层、错误形状都会报错。
    返回值可直接传给 calibrate_model(..., column_scores=scores)。
    """
    if isinstance(analysis_dirs, (str, Path)):
        analysis_dirs = [analysis_dirs]
    result, shapes = {}, {}
    for directory in analysis_dirs:
        root = Path(directory).expanduser().resolve()
        files = sorted((root / "layers").glob("*.json"))
        if not files:
            raise FileNotFoundError(f"没有找到分析文件：{root / 'layers'}")
        for path in files:
            values, metadata = load_column_scores(path)
            weight_name = metadata["weight_name"]
            if not isinstance(weight_name, str) or not weight_name.endswith(".weight"):
                raise ValueError(f"无效的权重名称：{path}")
            name = weight_name.removesuffix(".weight")
            if name in result:
                raise ValueError(f"重复的层分数：{name}；请只选同一组分析结果。")
            result[name], shapes[name] = values, metadata["shape"]
    split_model_column_scores(model, result, block_path=block_path)
    for name, shape in shapes.items():
        if list(model.get_submodule(name).weight.shape) != shape:
            raise ValueError(f"{name}: 分数文件与当前模型的权重形状不同。")
    return result


@torch.no_grad()
def prepare_block_for_column_mixed_precision(
    block, column_scores, *, bit_ratios=None, target_avg_bits=None,
    group_size=128, init_method="kmeans", max_iters=50, tol=1e-5,
    max_samples=262144, seed=0, start_index=0, chunk_size=65536,
    min_ratio=1e-4, init_device=None, show_progress=True,
    codebook_weighting="none",
    codebook_rows=-1,
    codebook_init_weighting=None,
):
    """
    根据原始模型上预先算好的列分数，准备一个 block 的混合精度裁剪层。

    顺序：分配整列位宽 -> 按位宽重排 -> 行内分组、absmax 归一化
         -> 每层每种实际使用的位宽按 codebook_rows 独立拟合码本 -> 安装校准层。
    每种位宽的列数为 group_size 的倍数；每个组只包含一种位宽。
    码本中心、列位宽和原始权重冻结，只有各组 clip_ratio 可学习。
    本函数不执行校准、不保存文件；返回以相对层名为键的 JSON 统计。
    codebook_weighting选择Lloyd更新是否加权；codebook_init_weighting独立选择分位数初始化是否加权。
    初始化参数None时沿用更新策略，保留旧行为。任一步使用score均使用同一份位宽分配列分数。
    codebook_rows=-1每矩阵每位宽一套码本；正整数按输出行区间分开拟合。
    """
    targets = _linear_targets(block)
    scores = _check_scores(targets, column_scores)
    if codebook_weighting not in ("none", "score"):
        raise ValueError("codebook_weighting 应为 none 或 score。")
    codebook_init_weighting = codebook_weighting if codebook_init_weighting is None else codebook_init_weighting
    if codebook_init_weighting not in ("none", "score"):
        raise ValueError("codebook_init_weighting 应为 None、none 或 score。")
    codebook_rows = validate_codebook_rows(codebook_rows)
    for name, value in (("group_size", group_size), ("max_iters", max_iters),
                        ("max_samples", max_samples), ("chunk_size", chunk_size)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f"{name} 必须为正整数。")
    if (isinstance(seed, bool) or not isinstance(seed, Integral)
            or isinstance(start_index, bool) or not isinstance(start_index, Integral)
            or start_index < 0):
        raise ValueError("seed 应为整数，start_index 应为非负整数。")
    if init_method not in ("quantile", "kmeans"):
        raise ValueError("init_method 应为 quantile 或 kmeans。")
    if not 0 < min_ratio < 1:
        raise ValueError("min_ratio 应在 (0, 1) 内。")

    # 所有层先完成可行性检查与分配，再拟合码本；失败时不留下半个已替换 block。
    allocations = {}
    for name, linear in targets:
        allocations[name] = allocate_column_bits(
            scores[name], bit_ratios=bit_ratios, out_features=linear.out_features,
            column_alignment=group_size, target_avg_bits=target_avg_bits,
        )

    replacements, report = [], {}
    for index, (name, linear) in enumerate(targets):
        column_bits, allocation = allocations[name]
        fit_device = linear.weight.device if init_device is None else torch.device(init_device)
        weight = linear.weight.detach().to(device=fit_device, dtype=torch.float32)
        normalized_by_bit = normalized_weight_for_codebooks(weight, column_bits, group_size)
        codebooks, initialization = {}, {}
        for bit, normalized in normalized_by_bit.items():
            # 各层、各位宽使用独立且可复现的种子；位宽候选的增删不影响其它码本种子。
            book_seed = int(seed) + 8 * (int(start_index) + index) + bit - 1
            importance = None
            if codebook_weighting == "score" or codebook_init_weighting == "score":
                # 布局按位宽稳定排序；同位宽区段内部仍按原始列号升序排列。
                original_columns = torch.nonzero(column_bits == bit, as_tuple=False).reshape(-1)
                importance = scores[name].index_select(0, original_columns)
            tables, row_reports = [], []
            for band, (row_start, row_stop) in enumerate(codebook_row_ranges(linear.out_features, codebook_rows)):
                options = dict(n_bits=bit, method=init_method, max_iters=int(max_iters), tol=tol,
                               max_samples=int(max_samples), seed=book_seed+104729*band,
                               chunk_size=int(chunk_size), return_info=True)
                values = normalized[row_start:row_stop]
                if importance is not None:
                    centers, info = init_weighted_scalar_codebook(values, importance,
                        init_weighting=codebook_init_weighting, update_weighting=codebook_weighting, **options)
                    info.update({"importance_source": "same_column_scores_as_bit_allocation",
                                 "importance_granularity": "column_shared_across_output_rows",
                                 "error_domain": "group_absmax_normalized_weight"})
                else:
                    centers, info = init_scalar_codebook(values, **options)
                tables.append(centers)
                row_reports.append({"row_start": row_start, "row_stop": row_stop, **info})
            if codebook_rows == -1:
                centers = tables[0]
                # 保留旧单码本报告字段和随机种子。
                info = {key: value for key, value in row_reports[0].items()
                        if key not in ("row_start", "row_stop")}
            else:
                centers = torch.stack(tables)
                info = {"method": "row_banded_" + row_reports[0]["method"],
                        "codebook_rows": codebook_rows, "num_codebooks": len(tables),
                        "centers_per_codebook": 2**bit, "row_bands": row_reports}
            codebooks[bit] = centers
            initialization[str(bit)] = {
                **info, "normalized_centers": centers.detach().cpu().tolist(),
            }
        replacement = ColumnMixedPrecisionLinear.from_linear(
            linear, column_bits, codebooks, group_size=int(group_size),
            min_clip_ratio=min_ratio, init_clip_ratio=1.0, chunk_size=int(chunk_size),
            codebook_rows=codebook_rows,
        )
        replacements.append((name, replacement))
        report[name] = {
            "method": "column_mixed_codebook",
            "weight_shape": list(linear.weight.shape),
            "group_size": int(group_size),
            "min_clip_ratio": float(min_ratio),
            "codebook_weighting": codebook_weighting,
            "codebook_rows": codebook_rows,
            "codebook_init_weighting": codebook_init_weighting,
            "allocation": allocation,
            "layout": replacement.get_layout_metadata(),
            "initialization_by_bit": initialization,
        }
        del weight, normalized_by_bit, codebooks
        if show_progress:
            counts = {bit: info["num_columns"]
                      for bit, info in allocation["per_bit"].items()}
            print(f"[{index + 1}/{len(targets)}] {name}: 列数 {counts}, "
                  f"平均索引位宽={allocation['actual_avg_index_bits_per_weight']:.6f}",
                  flush=True)

    # 先冻结旧参数，再安装新层，避免把新建的 clip_ratio 也冻结。
    block.requires_grad_(False)
    block.eval()
    for name, replacement in replacements:
        parent_name, _, child_name = name.rpartition(".")
        parent = block.get_submodule(parent_name) if parent_name else block
        replacement.eval()
        setattr(parent, child_name, replacement)
    return report
