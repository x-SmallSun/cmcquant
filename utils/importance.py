"""逐权重重要性评分接口。"""

from collections.abc import Mapping

import torch


_IMPORTANCE_RULES = {}


def register_importance(name):
    """
    注册评分函数。

    函数签名：
        rule(weight_fp32, stats) -> scores

    weight_fp32:
        已 detach 的二维 FP32 权重。

    scores:
        与权重同形状的浮点 Tensor。
        分数必须非负且有限。
        数值越大，表示越优先保护。
    """
    if (
        not isinstance(name, str)
        or not name
        or name != name.strip()
    ):
        raise ValueError(
            "评分方法名称必须是非空字符串，"
            "且不能包含首尾空格。"
        )

    def decorator(function):
        if not callable(function):
            raise TypeError(
                "评分规则必须可调用。"
            )

        if name in _IMPORTANCE_RULES:
            raise ValueError(
                f"评分方法已注册：{name}"
            )

        _IMPORTANCE_RULES[name] = function

        return function

    return decorator


def list_importance_methods():
    """返回已经注册的方法名称。"""
    return tuple(
        sorted(_IMPORTANCE_RULES)
    )


def _read_stat(
    stats,
    key,
    weight,
    *,
    nonnegative=False,
):
    """
    读取统计量。

    要求与权重同形状，
    并转换到当前权重的设备与 FP32。
    """
    if key not in stats:
        raise ValueError(
            f"当前评分方法缺少统计量：{key}"
        )

    value = stats[key]

    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
    ):
        raise TypeError(
            f"stats[{key!r}] 必须是浮点 Tensor。"
        )

    if tuple(value.shape) != tuple(weight.shape):
        raise ValueError(
            f"stats[{key!r}] 的形状为 "
            f"{tuple(value.shape)}，"
            f"要求与权重形状 "
            f"{tuple(weight.shape)} 一致。"
        )

    value = value.detach().to(
        device=weight.device,
        dtype=torch.float32,
    )

    if not torch.isfinite(value).all().item():
        raise ValueError(
            f"stats[{key!r}] 转换为 FP32 后"
            "包含 NaN/Inf。"
        )

    if (
        nonnegative
        and (value < 0).any().item()
    ):
        raise ValueError(
            f"stats[{key!r}] 必须非负。"
        )

    return value


@register_importance("magnitude")
def _magnitude(weight, stats):
    """s = abs(W)。"""
    return weight.abs()


@register_importance("gradient_abs")
def _gradient_abs(weight, stats):
    """s = mean_batch(abs(dL / dW_hat))。"""
    value = _read_stat(
        stats,
        "mean_abs_grad",
        weight,
        nonnegative=True,
    )

    return value.clone()


@register_importance("gradient_sq")
def _gradient_sq(weight, stats):
    """s = mean_batch((dL / dW_hat) ** 2)。"""
    value = _read_stat(
        stats,
        "mean_sq_grad",
        weight,
        nonnegative=True,
    )

    return value.clone()


@register_importance("curvature_error")
def _curvature_error(weight, stats):
    """
    s = curvature_diag * (W_hat - W) ** 2。

    curvature_diag:
        采集器明确选定的非负曲率近似。

        来源由采集器记录，例如：
        重建损失的曲率近似，或 Fisher 代理。

    quantized_weight:
        与计算曲率所采用的工作配置对应的
        量化重建权重。
    """
    curvature = _read_stat(
        stats,
        "curvature_diag",
        weight,
        nonnegative=True,
    )

    quantized_weight = _read_stat(
        stats,
        "quantized_weight",
        weight,
    )

    error = quantized_weight - weight

    return curvature * error.square()


@torch.no_grad()
def compute_importance(
    weight,
    *,
    method="magnitude",
    stats=None,
):
    """
    统一评分入口。

    输入：
        weight:
            原始浮点权重。
            形状：[out_features, in_features]。

        method:
            magnitude
            gradient_abs
            gradient_sq
            curvature_error

            也可以使用 register_importance()
            注册其他方法。

        stats:
            由采集器提供的统计字典。

            magnitude:
                无需额外统计。

            gradient_abs:
                mean_abs_grad。

            gradient_sq:
                mean_sq_grad。

            curvature_error:
                curvature_diag、
                quantized_weight。

            所有统计 Tensor 必须与 weight 同形状。
            通道级统计由采集器显式扩展至权重形状。

    返回：
        scores:
            与 weight 同形状、同设备的连续 FP32 Tensor。
            无计算图。
            所有元素非负且有限。

    规则：
        不修改传入的权重与统计量。
        方法未知、缺少统计、数据非法时直接报错。
        排序和位宽选择由分配器负责。
    """
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.numel() == 0
        or not weight.is_floating_point()
    ):
        raise ValueError(
            "weight 必须是非空二维浮点 Tensor。"
        )

    if not isinstance(method, str):
        raise TypeError(
            "method 必须是字符串。"
        )

    if method not in _IMPORTANCE_RULES:
        raise ValueError(
            f"未知评分方法：{method}。"
            f"可用方法：{list_importance_methods()}"
        )

    if stats is None:
        stats = {}
    elif not isinstance(stats, Mapping):
        raise TypeError(
            "stats 必须是字典或其他 Mapping。"
        )

    weight_fp32 = weight.detach().to(
        dtype=torch.float32
    )

    if not torch.isfinite(
        weight_fp32
    ).all().item():
        raise ValueError(
            "原始权重转换为 FP32 后"
            "包含 NaN/Inf。"
        )

    scores = _IMPORTANCE_RULES[method](
        weight_fp32,
        stats,
    )

    if (
        not isinstance(scores, torch.Tensor)
        or not scores.is_floating_point()
    ):
        raise TypeError(
            "评分函数必须返回浮点 Tensor。"
        )

    if tuple(scores.shape) != tuple(weight.shape):
        raise ValueError(
            "评分结果形状必须与原始权重一致。"
        )

    scores = scores.detach().to(
        device=weight.device,
        dtype=torch.float32,
    )

    if not torch.isfinite(scores).all().item():
        raise ValueError(
            "评分结果转换为 FP32 后"
            "包含 NaN/Inf。"
        )

    if (scores < 0).any().item():
        raise ValueError(
            "评分结果必须非负，"
            "数值越大表示越重要。"
        )

    return scores.contiguous()