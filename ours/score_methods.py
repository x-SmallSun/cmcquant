"""纯列评分接口：读取一维统计向量，不运行模型、不修改权重、不写文件。"""

import hashlib
import math
from collections.abc import Mapping
from numbers import Integral, Real

import torch


SCORE_METHODS = ("random", "magnitude", "hessian", "gradient", "fisher", "hybrid", "hessian_fisher", "hessian_gradient", "gradient_power")
STATISTIC_FIELDS = ("mean_abs_weight_per_column", "input_hessian_diag",
                    "mean_abs_gradient_per_column", "mean_squared_gradient_per_column")
REQUIRED_STATISTICS = {
    "random": (), "magnitude": ("mean_abs_weight_per_column",),
    "hessian": ("input_hessian_diag",), "gradient": ("mean_abs_gradient_per_column",),
    "fisher": ("mean_squared_gradient_per_column",),
    "hybrid": ("input_hessian_diag", "mean_abs_gradient_per_column"),
    "hessian_fisher": ("input_hessian_diag", "mean_squared_gradient_per_column"),
    "hessian_gradient": ("input_hessian_diag", "mean_abs_gradient_per_column"),
    "gradient_power": ("mean_abs_gradient_per_column",),
}
FORMULAS = {
    "random": "independent random column ranks, stable seed per layer",
    "magnitude": "mean_output_row(abs(W_ij))",
    "hessian": "mean_input_token(x_j**2), proportional to linear reconstruction Hessian diagonal",
    "gradient": "mean_output_row(mean_sample(abs(dCE_sample/dW_ij)))",
    "fisher": "mean_output_row(mean_sample((dCE_sample/dW_ij)**2))",
    "hybrid": "mean_input_token(x_j**2) * mean_output_row(mean_sample(abs(dCE_sample/dW_ij)))",
    "hessian_fisher": "a * L1(input_hessian_diag) + (1-a) * L1(mean_squared_gradient_per_column), 0<=a<=0.5",
    "hessian_gradient": "a * L1(input_hessian_diag) + (1-a) * L1(mean_abs_gradient_per_column), 0<=a<=0.5",
    "gradient_power": "L1(mean_abs_gradient_per_column**p), p>0; mean(abs(dCE/dW)) before power",
}


def validate_score_method(method):
    if method not in SCORE_METHODS:
        raise ValueError(f"未知评分方法 {method!r}；支持 {SCORE_METHODS}。")
    return method


def validate_score_parameters(method, hessian_alpha=None, *, score_power=None):
    """融合方法显式指定a；gradient_power显式指定p；拒绝会被忽略的参数。"""
    validate_score_method(method)
    if method == "gradient_power":
        if (isinstance(score_power, bool) or not isinstance(score_power, Real)
                or not math.isfinite(score_power) or score_power <= 0):
            raise ValueError("gradient_power须显式提供有限且大于0的score_power，例如0.5、0.75或1。")
    elif score_power is not None:
        raise ValueError("score_power仅用于gradient_power评分。")
    if method not in ("hessian_fisher", "hessian_gradient"):
        if hessian_alpha is not None:
            raise ValueError("hessian_alpha仅用于hessian_fisher或hessian_gradient评分。")
        return None
    if (isinstance(hessian_alpha, bool) or not isinstance(hessian_alpha, Real)
            or not math.isfinite(hessian_alpha) or not 0 <= hessian_alpha <= 0.5):
        raise ValueError(f"{method}须显式提供有限的hessian_alpha，范围为[0,0.5]。")
    return float(hessian_alpha)


def score_parameter_metadata(method, hessian_alpha=None, *, score_power=None):
    alpha = validate_score_parameters(method, hessian_alpha, score_power=score_power)
    if method == "gradient_power":
        return {"score_power": float(score_power), "normalization": "per_weight_matrix_l1",
                "granularity": "input_column", "base_statistic": "mean_abs_gradient_per_column",
                "transformation_order": "mean_absolute_gradient_then_power_then_normalize"}
    if alpha is None:
        return {}
    if method == "hessian_gradient":
        return {"hessian_alpha": alpha, "gradient_beta": 1.0-alpha,
                "normalization": "per_weight_matrix_l1", "hessian_alpha_range": [0.0, 0.5],
                "granularity": "input_column", "gradient_statistic": "mean_sample_and_output_row_of_absolute_ce_weight_gradient"}
    return {"hessian_alpha": alpha, "fisher_beta": 1.0-alpha,
            "normalization": "per_weight_matrix_l1", "hessian_alpha_range": [0.0, 0.5],
            "granularity": "input_column", "fisher_statistic": "mean_sample_and_output_row_of_squared_ce_weight_gradient"}


def _normalize_nonnegative_mass(value, *, layer_name, field, coefficient):
    maximum = value.max().item()
    if maximum == 0:
        if coefficient == 0:
            return torch.zeros_like(value)
        raise ValueError(f"{layer_name}: {field}全零且系数非零，无法归一化；不会擅自改变融合系数。")
    # 先共同缩放再求和，防止极大数求和溢出；不添加会淹没微小Fisher值的固定epsilon。
    scaled = value/maximum
    return scaled/scaled.sum()


def _normalized_gradient_power(value, power, *, layer_name):
    if value.max().item() == 0:
        raise ValueError(f"{layer_name}: 绝对梯度列统计全零，无法进行幂次归一化。")
    # 在对数域计算相对幂次，避免先除最大值导致微小比值在开方前下溢。
    # 零值保持为零；不添加会改变相对重要性的固定epsilon。
    positive = value > 0
    logs = value[positive].log()
    relative = ((logs-logs.max())*float(power)).exp()
    result = torch.zeros_like(value)
    result[positive] = relative/relative.sum()
    return result


@torch.no_grad()
def compute_column_scores_from_statistics(statistics, *, method="hybrid", num_columns,
                                         seed=0, layer_name="", hessian_alpha=None, score_power=None):
    """
    返回原列顺序的 CPU FP64 分数。Hessian 指输入二阶矩，不是模型 CE 的完整 Hessian。
    Fisher 使用逐样本梯度先平方再平均，不能由平均绝对梯度平方代替。
    hessian_fisher/hessian_gradient先在每个矩阵的全部输入列上分别L1归一化，再按a和1-a融合。
    hessian_gradient使用逐样本梯度先取绝对值再平均，不使用平方梯度。
    a须显式传入且位于[0,0.5]；不改变旧hybrid乘法定义。
    gradient_power对已汇总列向量取p次幂，再在矩阵内L1归一化；不是逐元素开方后再平均。
    p须显式传入且为有限正数；p=2也不等于先平方再平均的Fisher。
    random 使用独立生成器与层名哈希，不改变后续码本/校准使用的全局随机状态。
    """
    alpha = validate_score_parameters(method, hessian_alpha, score_power=score_power)
    if isinstance(num_columns, bool) or not isinstance(num_columns, Integral) or num_columns < 1:
        raise ValueError("num_columns 应为正整数。")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed 应为整数。")
    if not isinstance(statistics, Mapping):
        raise TypeError("statistics 应为列统计字典。")
    if method == "random":
        digest = hashlib.sha256(f"{int(seed)}:{layer_name}".encode("utf-8")).digest()
        generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "little") % (2**63-1))
        return torch.randperm(int(num_columns), generator=generator).to(torch.float64)+1
    vectors = []
    for field in REQUIRED_STATISTICS[method]:
        if field not in statistics:
            raise ValueError(f"{layer_name}: {method} 缺少原始统计 {field}；请重新收集，不能从其它均值推算。")
        value = torch.as_tensor(statistics[field], dtype=torch.float64).detach().to(device="cpu", copy=True)
        if (value.ndim != 1 or value.numel() != num_columns or not torch.isfinite(value).all().item()
                or (value < 0).any().item()):
            raise ValueError(f"{layer_name}: {field} 应为长度 {num_columns} 的有限非负向量。")
        vectors.append(value)
    if method == "gradient_power":
        result = _normalized_gradient_power(vectors[0], score_power, layer_name=layer_name)
    elif method in ("hessian_fisher", "hessian_gradient"):
        hessian = _normalize_nonnegative_mass(vectors[0], layer_name=layer_name,
                    field="input_hessian_diag", coefficient=alpha)
        gradient_statistic = _normalize_nonnegative_mass(vectors[1], layer_name=layer_name,
                    field=REQUIRED_STATISTICS[method][1], coefficient=1-alpha)
        result = alpha*hessian + (1-alpha)*gradient_statistic
    else:
        result = vectors[0] if len(vectors) == 1 else vectors[0]*vectors[1]
    if not torch.isfinite(result).all().item() or result.sum().item() <= 0:
        raise ValueError(f"{layer_name}: {method} 分数全为零或非有限，无法进行重要性分配。")
    return result.contiguous()
