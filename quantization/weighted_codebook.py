"""使用调用方给定分数拟合共享标量码本；不指定任何重要性公式。

二维 values 配一维列分数时，列分数在所有输出行间共享。
加权更新时在正权重样本中均匀抽样；普通更新时在全部值中均匀抽样。
初始化和中心更新独立选择是否使用分数，避免重要性抽样造成重复加权。
"""

import math
from numbers import Integral

import torch

from quantization.codebook import encode_scalar
from quantization.codebook_init import init_scalar_codebook


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} 应为正整数。")
    return int(value)


@torch.no_grad()
def init_weighted_scalar_codebook(
    values, sample_weight, n_bits=4, *, method="kmeans", max_iters=50, tol=1e-5,
    max_samples=262144, seed=0, chunk_size=65536, return_info=False,
    init_weighting=None, update_weighting="score",
):
    """
    按update_weighting拟合加权或普通平方误差，中心为升序FP32。
    本函数不执行归一化，调用方传什么域的数据，就优化什么域的误差。

    sample_weight 支持 [num_columns]（二维 values 时按列广播），或与 values
    同形状/展平的一维逐元素分数。列模式不会构造完整 [out,in] 分数矩阵。
    K=2**n_bits；quantile仅初始化，kmeans继续Lloyd迭代。
    init_weighting=None沿用update_weighting，保留原来默认两步都加权的行为。
    init_weighting=score/none选择加权/普通分位数，update_weighting=score/none选择加权/普通均值更新。
    普通更新包含零分数值，不能因初始化加权而把这些值排除在拟合目标外。
    正权重样本不足K个时允许重复中心；整个区段全零分数时退回普通拟合并记录原因。
    """
    if (not isinstance(values, torch.Tensor) or values.ndim < 1 or values.numel() == 0
            or not values.is_floating_point() or values.device.type not in ("cpu", "cuda")):
        raise ValueError("values 应为 CPU/CUDA 上非空浮点 Tensor。")
    if not torch.isfinite(values).all().item():
        raise ValueError("values 含 NaN/Inf。")
    n_bits = _positive_integer(n_bits, "n_bits")
    max_iters = _positive_integer(max_iters, "max_iters")
    max_samples = _positive_integer(max_samples, "max_samples")
    chunk_size = _positive_integer(chunk_size, "chunk_size")
    if n_bits > 8 or method not in ("quantile", "kmeans"):
        raise ValueError("n_bits 应为1~8，method 应为 quantile 或 kmeans。")
    if update_weighting not in ("none", "score"):
        raise ValueError("update_weighting 应为 none 或 score。")
    init_weighting = update_weighting if init_weighting is None else init_weighting
    if init_weighting not in ("none", "score"):
        raise ValueError("init_weighting 应为 None、none 或 score。")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed 应为整数。")
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
        raise ValueError("tol 应为有限非负数。")
    if not isinstance(sample_weight, torch.Tensor) or not sample_weight.is_floating_point():
        raise TypeError("sample_weight 应为浮点 Tensor。")
    column_mode = values.ndim == 2 and sample_weight.ndim == 1 and sample_weight.numel() == values.shape[1]
    element_mode = (sample_weight.shape == values.shape or
                    (sample_weight.ndim == 1 and sample_weight.numel() == values.numel()))
    if not column_mode and not element_mode:
        raise ValueError("sample_weight 应为二维 values 的列向量，或同形状/展平的逐元素分数。")
    weights = sample_weight.detach().reshape(-1).to(device=values.device, dtype=torch.float64)
    if not torch.isfinite(weights).all().item() or (weights < 0).any().item():
        raise ValueError("sample_weight 应有限且非负。")
    maximum = weights.max().item()
    if maximum == 0 or (init_weighting == "none" and update_weighting == "none"):
        centers, info = init_scalar_codebook(
            values, n_bits=n_bits, method=method, max_iters=max_iters, tol=tol,
            max_samples=max_samples, seed=int(seed), chunk_size=chunk_size, return_info=True)
        info.update({"requested_weighting": "provided_scores" if update_weighting == "score" else "uniform",
                     "effective_weighting": "uniform_zero_score_fallback" if maximum == 0 else "uniform",
                     "initialization_weighting": init_weighting, "update_weighting": update_weighting,
                     "effective_initialization_weighting": "none", "effective_update_weighting": "none",
                     "fallback_reason": "all_scores_zero" if maximum == 0 else None,
                     "weight_broadcast": "column" if column_mode else "element",
                     "weight_normalization_max": maximum,
                     "n_positive_weight_values": int((weights > 0).sum().item()) * (values.shape[0] if column_mode else 1),
                     "initial_weighted_mse": None, "final_weighted_mse": None,
                     "weighted_mse_history": []})
        return (centers, info) if return_info else centers
    # 共同正比例缩放不改变加权最优中心；FP64保留很小的Fisher/梯度乘积分数。
    weights = weights/maximum
    positive = torch.nonzero(weights > 0, as_tuple=False).reshape(-1)
    positive_support = positive.numel() * (values.shape[0] if column_mode else 1)
    support = positive_support if update_weighting == "score" else values.numel()
    sampled = support > max_samples
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    positions = (torch.randint(support, (max_samples,), generator=generator, device="cpu").to(values.device)
                 if sampled else torch.arange(support, device=values.device))
    if update_weighting == "none":
        indices = positions
        selected_weights = weights[indices % values.shape[1]] if column_mode else weights[indices]
    elif column_mode:
        columns = positive[positions % positive.numel()]
        indices = (positions//positive.numel())*values.shape[1]+columns
        selected_weights = weights[columns]
    else:
        indices = positive[positions]
        selected_weights = weights[indices]
    samples = values.detach().reshape(-1).index_select(0, indices).float()
    if not torch.isfinite(samples).all().item():
        raise ValueError("拟合样本转换成FP32后含 NaN/Inf。")
    samples64 = samples.double()
    mass_total = selected_weights.sum()
    n_centers = 2**n_bits
    if init_weighting == "score" and mass_total.item() == 0:
        raise ValueError("抽样数据中的分数全部为零，无法加权初始化；请增大max_samples或使用普通初始化。")
    if init_weighting == "score":
        sorted_values, order = samples.sort()
        cumulative = selected_weights[order].cumsum(0)
        cumulative = cumulative/cumulative[-1]
        quantiles = (torch.arange(n_centers, device=values.device, dtype=torch.float64)+0.5)/n_centers
        locations = torch.searchsorted(cumulative, quantiles).clamp_max(samples.numel()-1)
        centers = sorted_values[locations].clone()
    else:
        quantiles = (torch.arange(n_centers, device=values.device, dtype=torch.float32)+0.5)/n_centers
        centers = torch.quantile(samples, quantiles).clone()
    initial_centers = centers.clone()
    weighted_history, unweighted_history = [], []
    n_iters, converged = 0, None if method == "quantile" else False
    fit_weights = selected_weights if update_weighting == "score" else torch.ones_like(selected_weights)

    def weighted_mse(errors):
        return (errors.sum()/mass_total).item() if mass_total.item() > 0 else None

    def assignment(current):
        labels = encode_scalar(samples, current, chunk_size=chunk_size).long()
        errors = (samples64-current[labels].double()).square()
        return labels, errors, errors*selected_weights

    if method == "kmeans":
        for _ in range(max_iters):
            labels, errors, weighted_errors = assignment(centers)
            weighted_history.append(weighted_mse(weighted_errors))
            unweighted_history.append(errors.mean().item())
            masses = torch.zeros(n_centers, device=values.device, dtype=torch.float64)
            sums = torch.zeros_like(masses)
            masses.scatter_add_(0, labels, fit_weights)
            sums.scatter_add_(0, labels, fit_weights*samples64)
            occupied = masses > 0
            updated = centers.clone()
            updated[occupied] = (sums[occupied]/masses[occupied]).float()
            empty = int((~occupied).sum().item())
            fit_errors = weighted_errors if update_weighting == "score" else errors
            if empty and fit_errors.max().item() > 0:
                count = min(empty, samples.numel())
                worst = torch.topk(fit_errors, k=count, largest=True, sorted=True).indices
                replacements = samples[worst].repeat((empty+count-1)//count)
                updated[~occupied] = replacements[:empty]
            updated = updated.sort().values
            shift = (updated-centers).abs().max().item()
            centers = updated
            n_iters += 1
            if shift <= tol:
                converged = True
                break
    _, errors, weighted_errors = assignment(centers)
    weighted_history.append(weighted_mse(weighted_errors))
    unweighted_history.append(errors.mean().item())
    info = {"method": ("weighted_" if update_weighting == "score" else "score_init_unweighted_")+method,
            "n_bits": n_bits, "n_centers": n_centers,
            "requested_weighting": "provided_scores" if update_weighting == "score" else "uniform",
            "effective_weighting": "provided_scores" if update_weighting == "score" else "uniform",
            "initialization_weighting": init_weighting, "update_weighting": update_weighting,
            "effective_initialization_weighting": init_weighting, "effective_update_weighting": update_weighting,
            "objective": ("sum(sample_weight * (value - center[index])**2)" if update_weighting == "score"
                          else "sum((value - center[index])**2)"),
            "weight_broadcast": "column" if column_mode else "element",
            "weight_normalization_max": maximum, "n_positive_weight_values": positive_support,
            "n_input_values": values.numel(), "n_sampled_values": samples.numel(),
            "sampled_with_replacement": sampled,
            "sampling": "uniform_over_positive_weight_values" if update_weighting == "score" else "uniform_over_all_values",
            "seed": int(seed), "n_iters": n_iters, "converged": converged,
            "initial_centers": initial_centers.cpu().tolist(),
            "initial_weighted_mse": weighted_history[0], "final_weighted_mse": weighted_history[-1],
            "weighted_mse_history": weighted_history,
            "initial_mse": unweighted_history[0], "final_mse": unweighted_history[-1],
            "mse_history": unweighted_history}
    return (centers, info) if return_info else centers
