"""GPTQ：完整输入 Hessian、Cholesky 逆因子和逐列误差补偿。

算法参考 https://github.com/IST-DASLab/gptq 。仅实现 nn.Linear 的模拟量化。
"""

import math

import torch

from utils.block_utils import disable_tf32


def _row_parameters(values, bits, symmetric):
    lower = values.amin(dim=1).clamp(max=0)
    upper = values.amax(dim=1).clamp(min=0)
    if symmetric:
        upper = torch.maximum(lower.abs(), upper)
        lower = torch.where(lower < 0, -upper, lower)
    empty = (lower == 0) & (upper == 0)
    lower = torch.where(empty, -torch.ones_like(lower), lower)
    upper = torch.where(empty, torch.ones_like(upper), upper)
    scale = (upper - lower) / (2**bits - 1)
    zero = (torch.full_like(scale, 2**(bits - 1)) if symmetric
            else torch.round(-lower / scale))
    return scale, zero


@torch.no_grad()
def quantize_weight_gptq(
    weight, hessian, *, n_bits=4, group_size=128, block_size=128,
    damp_percent=0.01, act_order=False, symmetric=False,
):
    """
    返回 (模拟量化权重, JSON 统计)，不原地修改 weight/hessian。

    Hessian 应为输入 x 的二阶统计，形状 [in_features, in_features]。
    group_size=-1 表示每输出行一套量化参数；正数允许最后一个短组。
    block_size 是误差批量更新块大小，与 Transformer block 和 group_size 不同。
    act_order 只改变处理顺序；返回权重会恢复原始列顺序。
    """
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.numel() == 0
            or not weight.is_floating_point()):
        raise ValueError("weight 应为非空二维浮点 Tensor。")
    columns = weight.shape[1]
    if hessian.shape != (columns, columns) or hessian.device != weight.device:
        raise ValueError("Hessian 的形状或设备与权重不匹配。")
    if not isinstance(n_bits, int) or isinstance(n_bits, bool) or not 1 <= n_bits <= 8:
        raise ValueError("n_bits 必须为 1~8 的整数。")
    if group_size != -1 and (not isinstance(group_size, int) or group_size < 1):
        raise ValueError("group_size 必须为正整数或 -1。")
    if not isinstance(block_size, int) or block_size < 1:
        raise ValueError("block_size 必须为正整数。")
    if not math.isfinite(damp_percent) or damp_percent < 0:
        raise ValueError("damp_percent 应为非负有限数。")
    if not torch.isfinite(weight).all().item() or not torch.isfinite(hessian).all().item():
        raise ValueError("权重或 Hessian 含 NaN/Inf。")

    with disable_tf32():
        working = weight.detach().float().clone()
        curvature = hessian.detach().float().clone()
        scale, zero = _row_parameters(working, n_bits, symmetric)
        dead = curvature.diagonal() == 0
        if (curvature.diagonal() < 0).any().item():
            raise ValueError("Hessian 对角线不应为负。")
        diagonal = torch.arange(columns, device=weight.device)
        curvature[diagonal[dead], diagonal[dead]] = 1
        working[:, dead] = 0
        if act_order:
            permutation = torch.argsort(curvature.diagonal(), descending=True)
            working = working[:, permutation]
            curvature = curvature[permutation][:, permutation]

        damping = float((damp_percent * curvature.diagonal().mean()).item())
        curvature[diagonal, diagonal] += damping
        factor, status = torch.linalg.cholesky_ex(curvature)
        if status.item() != 0:
            raise ValueError("Hessian 分解失败；请增大 damp_percent 或增加有效校准数据。")
        inverse = torch.cholesky_inverse(factor)
        inverse_factor = torch.linalg.cholesky(inverse, upper=True)
        del curvature, factor, inverse
        quantized = torch.empty_like(working)
        estimated_loss = torch.zeros((), device=weight.device, dtype=torch.float64)

        for start in range(0, columns, block_size):
            stop = min(columns, start + block_size)
            current = working[:, start:stop].clone()
            errors = torch.zeros_like(current)
            local_factor = inverse_factor[start:stop, start:stop]
            for local in range(stop - start):
                column = start + local
                if group_size != -1 and column % group_size == 0:
                    # 与原始 GPTQ 的 dynamic-groups 路径保持一致。
                    scale, zero = _row_parameters(
                        working[:, column:column + group_size], n_bits, symmetric,
                    )
                value = current[:, local]
                codes = (torch.round(value / scale) + zero).clamp(0, 2**n_bits - 1)
                reconstructed = (codes - zero) * scale
                quantized[:, column] = reconstructed
                error = (value - reconstructed) / local_factor[local, local]
                estimated_loss.add_(error.double().square().sum() / 2)
                current[:, local:] -= error[:, None] * local_factor[local, local:][None, :]
                errors[:, local] = error
            working[:, stop:] -= errors @ inverse_factor[start:stop, stop:]

        if act_order:
            quantized = quantized[:, torch.argsort(permutation)]
        if not torch.isfinite(quantized).all().item():
            raise FloatingPointError("GPTQ 输出出现 NaN/Inf。")
        result = quantized.to(dtype=weight.dtype)
        mse = (weight.detach().float() - result.float()).double().square().mean().item()
        return result, {
            "n_bit": n_bits, "group_size": group_size, "block_size": block_size,
            "damp_percent": damp_percent, "absolute_damping": damping,
            "act_order": bool(act_order), "symmetric": bool(symmetric),
            "dead_input_channels": int(dead.sum().item()), "weight_mse": mse,
            "estimated_reconstruction_loss": estimated_loss.item(),
            "weight_shape": list(weight.shape), "storage": "dequantized_float", "packed": False,
        }


class GPTQLinearQuantizer:
    """收集一个 Linear 的完整输入 Hessian；量化后释放该统计。"""

    def __init__(self, linear):
        self.linear = linear
        self.hessian = torch.zeros((linear.in_features, linear.in_features),
                                   device=linear.weight.device, dtype=torch.float32)
        self.num_sequences = 0
        self.num_tokens = 0

    @torch.no_grad()
    def add_batch(self, inputs):
        if inputs.ndim not in (2, 3) or inputs.shape[-1] != self.linear.in_features:
            raise ValueError("Linear 输入应为 [tokens, features] 或 [batch, tokens, features]。")
        count = 1 if inputs.ndim == 2 else inputs.shape[0]
        values = inputs.detach().reshape(-1, self.linear.in_features).float()
        total = self.num_sequences + count
        self.hessian.mul_(self.num_sequences / total)
        with disable_tf32():
            scaled = values.T * math.sqrt(2.0 / total)
            self.hessian.add_(scaled @ scaled.T)
        self.num_sequences = total
        self.num_tokens += len(values)

    @torch.no_grad()
    def quantize_(self, **kwargs):
        if not self.num_sequences:
            raise ValueError("尚未收集输入激活。")
        result, report = quantize_weight_gptq(self.linear.weight, self.hessian, **kwargs)
        self.linear.weight.copy_(result)
        report.update({"num_calibration_sequences": self.num_sequences,
                       "num_input_tokens": self.num_tokens,
                       "hessian_normalization": "2 * sum_token(x x^T) / num_sequences"})
        return report

    def free(self):
        self.hessian = None
