"""包含可学习分组裁剪的码本 Linear。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ours.clipping import LearnableGroupClipping


class CodebookLinear(nn.Module):
    """
    用于替换普通 nn.Linear。

    校准阶段：
        原始权重 W
            -> 当前量化权重 W_hat
            -> F.linear(inputs, W_hat, bias)

    原始 weight / bias 为冻结的 Parameter。
    clipping.clip_ratio 是当前唯一可学习参数。
    """

    def __init__(
        self,
        linear,
        codebook,
        *,
        group_size=128,
        min_ratio=1e-4,
        chunk_size=65536,
    ):
        super().__init__()

        if not isinstance(linear, nn.Linear):
            raise TypeError("linear 必须是普通 nn.Linear。")

        self.in_features = linear.in_features
        self.out_features = linear.out_features

        # 接管原 Parameter，共用存储，
        # 避免复制整份原始权重。
        #
        # 构造包装层时，也会冻结原 Linear 的这些参数。
        self.weight = linear.weight
        self.weight.requires_grad_(False)

        if linear.bias is None:
            self.register_parameter("bias", None)
        else:
            self.bias = linear.bias
            self.bias.requires_grad_(False)

        self.clipping = LearnableGroupClipping(
            self.weight,
            codebook,
            group_size=group_size,
            min_ratio=min_ratio,
            chunk_size=chunk_size,
        )

        self.group_size = self.clipping.group_size

        # 保留原 Linear 的训练 / 评估模式。
        self.train(linear.training)

    def forward(self, inputs):
        """
        inputs:
            [..., in_features]

        返回：
            [..., out_features]

        此处保留计算图，
        使输出损失能够更新裁剪参数。
        """
        quantized_weight = self.clipping(
            self.weight
        )

        return F.linear(
            inputs,
            quantized_weight,
            self.bias,
        )

    def clipping_parameters(self):
        """供校准优化器获取可学习的裁剪参数。"""
        return (
            self.clipping.clip_ratio,
        )

    @torch.no_grad()
    def project_(self):
        """每次 optimizer.step() 后调用。"""
        self.clipping.project_()

        return self

    def export_quantization_parameters(self):
        """返回 CPU 量化参数字典，交给实验脚本处理。"""
        return self.clipping.export_parameters()

    @torch.no_grad()
    def to_inference(self):
        """
        将当前结果固化为一个新的普通 nn.Linear。

        返回层保存最终模拟量化权重，
        前向时直接执行 F.linear。

        该方法返回新层，
        后续由模型替换函数安装到原位置。
        """
        quantized_weight = self.clipping(
            self.weight
        )

        result = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )

        result.weight.copy_(
            quantized_weight
        )

        if self.bias is not None:
            result.bias.copy_(
                self.bias
            )

        result.requires_grad_(False)
        result.train(self.training)

        return result

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"group_size={self.group_size}, "
            f"n_centers={self.clipping.codebook.numel()}"
        )