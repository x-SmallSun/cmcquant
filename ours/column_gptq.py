"""固定码本/组尺度的列混合精度GPTQ反馈；仅由校准/实验入口调用。"""

import math
import time
from numbers import Integral, Real

import torch
import torch.nn as nn

from ours.column_mixed_linear import ColumnMixedPrecisionLinear
from ours.inference_linear import CodebookInferenceLinear
from quantization.codebook_rows import encode_row_codebooks, lookup_row_codebooks
from utils.block_utils import disable_tf32


def validate_error_compensation(method, gptq_kwargs=None):
    """返回独立参数副本，不改变调用方配置；none不接受会被忽略的配置。"""
    if method not in ("none", "gptq"):
        raise ValueError("error_compensation 应为 none 或 gptq。")
    options = dict(gptq_kwargs or {})
    if method == "none":
        if options:
            raise ValueError("gptq_kwargs 只用于 error_compensation=gptq。")
        return {}
    unknown = set(options)-{"block_size", "damp_percent", "column_order"}
    if unknown:
        raise ValueError(f"未知GPTQ参数：{sorted(unknown)}")
    options = {"block_size": 128, "damp_percent": 0.01,
               "column_order": "high-to-low", **options}
    size, damp = options["block_size"], options["damp_percent"]
    if isinstance(size, bool) or not isinstance(size, Integral) or size < 1:
        raise ValueError("GPTQ block_size 应为正整数。")
    if isinstance(damp, bool) or not isinstance(damp, Real) or not math.isfinite(damp) or damp < 0:
        raise ValueError("GPTQ damp_percent 应为有限非负数。")
    if options["column_order"] not in ("high-to-low", "original"):
        raise ValueError("GPTQ column_order 应为 high-to-low 或 original。")
    return {**options, "block_size": int(size), "damp_percent": float(damp)}


def _processing_order(layer, column_order):
    # 返回物理布局中的列号；物理布局仍然低位宽在左，处理顺序不改变分组。
    if column_order == "original":
        return layer.inverse_permutation.clone()
    return torch.cat([torch.arange(start, stop, device=layer.weight.device)
                      for _, start, stop in reversed(layer._sections)])


@torch.no_grad()
def quantize_column_codebook_gptq(layer, hessian, *, block_size=128,
                                 damp_percent=0.01, column_order="high-to-low"):
    """
    返回(物理重排顺序的二维uint8索引, JSON报告)，不修改layer或hessian。
    hessian为原始输入列顺序的完整输入二阶矩[in,in]，不是任务CE Hessian。
    固定已学习的组尺度和各位宽码本；每列查询反馈修正后的权重最近码字。
    逐列更新当前计算块内的未处理列，跨块反馈用矩阵乘法批量完成。
    返回索引必须直接导出；对原始权重重新编码会抹掉反馈结果。
    """
    options = validate_error_compensation("gptq", {
        "block_size": block_size, "damp_percent": damp_percent, "column_order": column_order})
    if not isinstance(layer, ColumnMixedPrecisionLinear):
        raise TypeError("GPTQ码本反馈需要ColumnMixedPrecisionLinear；单一位宽也可用单区段列分配。")
    columns = layer.in_features
    if (not isinstance(hessian, torch.Tensor) or not hessian.is_floating_point()
            or tuple(hessian.shape) != (columns, columns) or hessian.device != layer.weight.device):
        raise ValueError("hessian应为与权重同设备的[in,in]浮点Tensor。")
    if not torch.isfinite(hessian).all().item() or not torch.isfinite(layer.weight).all().item():
        raise ValueError("权重或hessian包含NaN/Inf。")
    if not torch.allclose(hessian, hessian.T, rtol=1e-4, atol=1e-6):
        raise ValueError("hessian应为对称输入二阶矩。")
    started = time.perf_counter()
    order = _processing_order(layer, options["column_order"])
    original_order = layer.permutation.index_select(0, order)
    scales = layer.clipping.effective_scales().detach().float()
    if not torch.isfinite(scales).all().item() or (scales < 0).any().item():
        raise ValueError("最终组尺度应为有限非负数。")
    bits = layer.column_bits.index_select(0, original_order).cpu().tolist()
    physical_columns = order.cpu().tolist()
    codes = torch.empty(layer.weight.shape, device=layer.weight.device, dtype=torch.uint8)
    estimated_loss = torch.zeros((), device=layer.weight.device, dtype=torch.float64)

    with disable_tf32():
        working = layer.weight.detach().float().index_select(1, order)
        curvature = hessian.detach().float().index_select(0, original_order).index_select(1, original_order)
        diagonal = torch.arange(columns, device=layer.weight.device)
        dead = curvature.diagonal() == 0
        if (curvature.diagonal() < 0).any().item():
            raise ValueError("输入二阶矩的对角线不能为负。")
        curvature[diagonal[dead], diagonal[dead]] = 1
        working[:, dead] = 0
        damping = options["damp_percent"]*curvature.diagonal().mean().item()
        curvature[diagonal, diagonal] += damping
        factor, status = torch.linalg.cholesky_ex(curvature)
        if status.item() != 0:
            raise ValueError("输入二阶矩Cholesky分解失败，请增大gptq-damp-percent或增加校准数据。")
        inverse = torch.cholesky_inverse(factor)
        inverse_factor = torch.linalg.cholesky(inverse, upper=True)
        del curvature, factor, inverse
        if not torch.isfinite(inverse_factor).all().item():
            raise FloatingPointError("GPTQ逆因子包含NaN/Inf。")

        for start in range(0, columns, options["block_size"]):
            stop = min(columns, start+options["block_size"])
            current = working[:, start:stop].clone()
            errors = torch.empty_like(current)
            local_factor = inverse_factor[start:stop, start:stop]
            for local in range(stop-start):
                index = start+local
                physical = physical_columns[index]
                scale = scales[:, physical//layer.group_size, 0]
                safe = torch.where(scale > 0, scale, torch.ones_like(scale))
                value = current[:, local]
                normalized = (value/safe).clamp(-1, 1)[:, None]
                centers = getattr(layer.clipping, f"codebook_{bits[index]}")
                code = encode_row_codebooks(normalized, centers,
                    codebook_rows=layer.codebook_rows, chunk_size=layer.clipping.chunk_size)
                reconstructed = lookup_row_codebooks(code, centers,
                    codebook_rows=layer.codebook_rows)[:, 0]*scale
                codes[:, physical] = code[:, 0]
                error = (value-reconstructed)/local_factor[local, local]
                estimated_loss.add_(error.double().square().sum()/2)
                current[:, local:] -= error[:, None]*local_factor[local, local:][None, :]
                errors[:, local] = error
            working[:, stop:] -= errors@inverse_factor[start:stop, stop:]
            if not torch.isfinite(working[:, stop:]).all().item():
                raise FloatingPointError("GPTQ反馈权重包含NaN/Inf。")
        del working, inverse_factor

    loss = estimated_loss.item()
    if not math.isfinite(loss):
        raise FloatingPointError("GPTQ估计重建误差非有限。")
    return codes, {"method": "fixed_codebook_gptq", **options,
        "absolute_damping": damping, "dead_input_channels": int(dead.sum().item()),
        "weight_shape": list(layer.weight.shape), "group_size": layer.group_size,
        "codebook_rows": layer.codebook_rows, "processing_columns_original": original_order.cpu().tolist(),
        "processing_bitwidth_runs": [bit for bit, _, _ in reversed(layer._sections)] if column_order == "high-to-low" else None,
        "same_bit_order": "original_column_ascending", "physical_layout": "bitwidth_ascending_unchanged",
        "estimated_damped_reconstruction_loss": loss, "codebook_fixed": True, "group_scales_fixed": True,
        "feedback_dtype": "float32", "quantization_seconds": time.perf_counter()-started,
        "algorithm_reference": "https://github.com/IST-DASLab/gptq"}


@torch.no_grad()
def inference_layer_from_codes(layer, codes, *, inference_format="packed", inference_kwargs=None):
    """直接固化反馈索引，不再根据原始weight查询码本。"""
    if inference_format not in ("dense", "packed"):
        raise ValueError("inference_format应为dense或packed。")
    if inference_format == "dense" and inference_kwargs:
        raise ValueError("inference_kwargs只用于packed。")
    scales = layer.clipping.effective_scales().detach()
    sections = [{"n_bits": bit, "codes": codes[:, start:stop], "group_size": layer.group_size,
        "codebook_rows": layer.codebook_rows, "codebook": getattr(layer.clipping, f"codebook_{bit}"),
        "scales": scales[:, start//layer.group_size:stop//layer.group_size]}
        for bit, start, stop in layer._sections]
    packed = CodebookInferenceLinear.from_codes(sections, permutation=layer.permutation,
        bias=layer.bias, weight_dtype=layer.weight.dtype, **(inference_kwargs or {}))
    if inference_format == "packed":
        result = packed
    else:
        result = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None,
                           device=layer.weight.device, dtype=layer.weight.dtype)
        result.weight.copy_(packed.dequantize_weight(column_order="original"))
        if layer.bias is not None:
            result.bias.copy_(layer.bias)
    result.requires_grad_(False)
    result.train(layer.training)
    return result


@torch.no_grad()
def finalize_block_with_gptq_(block, quant_batches, *, run_block, device="cuda:0",
                              inference_format="packed", inference_kwargs=None,
                              show_progress=True, **gptq_kwargs):
    """逐Linear收集量化通路输入二阶矩并立即固化，最多同时保留一个完整Hessian。

    run_block(block,batch,device)由校准接口提供，避免与校准模块循环导入。
    当前Linear的输入包含本block内已固化上游层的反馈结果。
    """
    from gptq.quantizer import GPTQLinearQuantizer

    options = validate_error_compensation("gptq", gptq_kwargs)
    if not quant_batches:
        raise ValueError("GPTQ反馈需要非空校准输入。")
    targets = [(name, layer) for name, layer in block.named_modules()
               if isinstance(layer, ColumnMixedPrecisionLinear)]
    if not targets or any(not name for name, _ in targets):
        raise ValueError("请传入包含列混合精度校准层的block。")
    reports = {}
    for name, layer in targets:
        observer = GPTQLinearQuantizer(layer)
        calls = [0]
        def observe(module, args):
            observer.add_batch(args[0])
            calls[0] += 1
        handle = layer.register_forward_pre_hook(observe)
        try:
            try:
                for index, batch in enumerate(quant_batches):
                    run_block(block, batch, device)
                    if calls[0] != index+1:
                        raise ValueError(f"{name}: 每个校准批次应调用目标Linear一次。")
            finally:
                handle.remove()
            codes, report = quantize_column_codebook_gptq(layer, observer.hessian, **options)
            report.update({"num_calibration_sequences": observer.num_sequences,
                           "num_input_tokens": observer.num_tokens,
                           "hessian_normalization": "2 * sum_token(x x^T) / num_sequences",
                           "input_source": "quantized_prefix_and_already_finalized_upstream_linears"})
            replacement = inference_layer_from_codes(layer, codes,
                inference_format=inference_format, inference_kwargs=inference_kwargs)
        finally:
            observer.free()
        parent, _, child = name.rpartition(".")
        setattr(block.get_submodule(parent) if parent else block, child, replacement)
        reports[name] = report
        if show_progress:
            print(f"  码本GPTQ：{name}，列顺序={options['column_order']}", flush=True)
    return len(reports), {"method": "gptq", "stage": "after_clipping_before_block_propagation",
        "codebooks_refitted": False, "group_scales_reoptimized": False, **options, "layers": reports}
