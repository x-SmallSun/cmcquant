"""分组可学习裁剪：固定原始权重和码本，只学习每组量化范围。"""

import math

import torch
import torch.nn as nn

from quantization.codebook import decode_scalar, encode_scalar


class LearnableGroupClipping(nn.Module):
    """
    weight:
        原始浮点权重，[out_features, in_features]。

    codebook:
        当前 Linear 的固定归一化码本，[K]，值在 [-1, 1]。

    group_size:
        沿每行的输入维度分组，-1 表示整行一组。

    计算使用 FP32，返回权重的 dtype 与传入 weight 一致。
    原始权重由后续的 Linear 包装层保存并传入。
    """

    def __init__(
        self,
        weight,
        codebook,
        *,
        group_size=128,
        min_ratio=1e-4,
        chunk_size=65536,
    ):
        super().__init__()

        if (
            not isinstance(weight, torch.Tensor)
            or weight.ndim != 2
            or weight.numel() == 0
            or not weight.is_floating_point()
        ):
            raise ValueError("weight 必须是非空的二维浮点 Tensor。")

        if (
            not isinstance(codebook, torch.Tensor)
            or codebook.ndim != 1
            or not 1 <= codebook.numel() <= 256
            or not codebook.is_floating_point()
        ):
            raise ValueError(
                "codebook 必须是一维浮点 Tensor，包含 1~256 个中心。"
            )

        self.out_features, self.in_features = weight.shape

        if not isinstance(group_size, int):
            raise TypeError("group_size 必须是整数。")

        if group_size == -1:
            group_size = self.in_features

        if group_size <= 0:
            raise ValueError("group_size 必须为正整数或 -1。")

        assert self.in_features % group_size == 0, (
            f"输入维度 {self.in_features} 必须能被 "
            f"group_size={group_size} 整除。"
        )

        min_ratio = float(min_ratio)

        if not math.isfinite(min_ratio) or not 0 < min_ratio < 1:
            raise ValueError("min_ratio 必须在 (0, 1) 内。")

        if not isinstance(chunk_size, int) or chunk_size <= 0:
            raise ValueError("chunk_size 必须是正整数。")

        self.group_size = group_size
        self.n_groups = self.in_features // group_size
        self.min_ratio = min_ratio
        self.chunk_size = chunk_size

        with torch.no_grad():
            groups = weight.detach().to(
                dtype=torch.float32
            ).reshape(
                self.out_features,
                self.n_groups,
                self.group_size,
            )

            base_scales = groups.abs().amax(
                dim=-1,
                keepdim=True,
            )

            fixed_codebook = codebook.detach().to(
                device=weight.device,
                dtype=torch.float32,
            ).clone()

            if not torch.isfinite(base_scales).all().item():
                raise ValueError(
                    "原始权重转换为 FP32 后包含 NaN 或 Inf。"
                )

            if not torch.isfinite(fixed_codebook).all().item():
                raise ValueError(
                    "codebook 转换为 FP32 后包含 NaN 或 Inf。"
                )

            if (fixed_codebook.abs() > 1).any().item():
                raise ValueError(
                    "请传入基于组内 absmax 归一化权重拟合的码本。"
                )

        # 固定数据：不会被优化器更新。
        self.register_buffer(
            "base_scales",
            base_scales,
        )
        self.register_buffer(
            "codebook",
            fixed_codebook,
        )

        # 唯一可学习参数：[out_features, n_groups, 1]。
        # 初始值为 1，保留原来的 K-means 量化范围。
        self.clip_ratio = nn.Parameter(
            torch.ones_like(base_scales)
        )

    def get_thresholds(self):
        """返回有效阈值 t = 原始 absmax × 裁剪比例，保留梯度。"""
        ratio = self.clip_ratio.clamp(
            min=self.min_ratio,
            max=1.0,
        )

        return self.base_scales * ratio

    def forward(self, weight, *, return_codes=False):
        """
        从原始浮点权重构造当前裁剪参数下的模拟量化权重。

        返回：
            fake_weight:
                [out_features, in_features]。

            若 return_codes=True，额外返回 uint8 codes：
                [out_features, n_groups, group_size]。
                codes 尚未进行位打包。
        """
        if (
            not isinstance(weight, torch.Tensor)
            or not weight.is_floating_point()
        ):
            raise TypeError("weight 必须是浮点 Tensor。")

        if tuple(weight.shape) != (
            self.out_features,
            self.in_features,
        ):
            raise ValueError("weight 形状与初始化时不一致。")

        if weight.device != self.base_scales.device:
            raise ValueError(
                "weight 与裁剪模块必须位于同一设备。"
            )

        if any(
            tensor.dtype != torch.float32
            for tensor in (
                self.base_scales,
                self.codebook,
                self.clip_ratio,
            )
        ):
            raise TypeError(
                "裁剪模块的参数和 buffer 必须保持 FP32，"
                "请仅移动设备。"
            )

        # 这一步必须保留梯度。
        thresholds = self.get_thresholds()

        # 索引分配不求导。
        # 每次前向都根据当前阈值重新分配索引。
        with torch.no_grad():
            groups = weight.detach().to(
                dtype=torch.float32
            ).reshape(
                self.out_features,
                self.n_groups,
                self.group_size,
            )

            # 全零组使用 1 作除数，避免除零。
            # 最终重建仍乘以零阈值，因此保持全零。
            divisors = torch.where(
                self.base_scales > 0,
                thresholds,
                torch.ones_like(thresholds),
            )

            normalized = (
                groups / divisors
            ).clamp(-1.0, 1.0)

            codes = encode_scalar(
                normalized,
                self.codebook,
                chunk_size=self.chunk_size,
            )

        del groups, divisors, normalized

        # 外层乘法保留梯度，使损失能够更新 clip_ratio。
        decoded = decode_scalar(
            codes,
            self.codebook,
        )

        fake_groups = decoded * thresholds

        fake_weight = fake_groups.reshape(
            self.out_features,
            self.in_features,
        ).to(dtype=weight.dtype)

        if return_codes:
            return fake_weight, codes

        return fake_weight

    @torch.no_grad()
    def project_(self):
        """每次 optimizer.step() 后调用，将参数投影回合法范围。"""
        self.clip_ratio.clamp_(
            min=self.min_ratio,
            max=1.0,
        )

        return self

    @torch.no_grad()
    def export_parameters(self):
        """返回独立的 CPU 参数快照，供实验脚本保存。"""
        ratio = self.clip_ratio.clamp(
            min=self.min_ratio,
            max=1.0,
        )

        return {
            "weight_shape": (
                self.out_features,
                self.in_features,
            ),
            "group_size": self.group_size,
            "min_ratio": self.min_ratio,
            "codebook": (
                self.codebook.detach().cpu().clone()
            ),
            "base_scales": (
                self.base_scales.detach().cpu().clone()
            ),
            "clip_ratio": (
                ratio.detach().cpu().clone()
            ),
            # 最终重建：
            # decode_scalar(codes, codebook) * scales
            "scales": (
                self.get_thresholds().detach().cpu().clone()
            ),
        }

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"group_size={self.group_size}, "
            f"n_centers={self.codebook.numel()}"
        )