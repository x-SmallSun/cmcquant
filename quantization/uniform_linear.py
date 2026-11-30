"""使用分组均匀量化权重的线性层。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantization.uniform import (
    quantize_uniform,
    dequantize_uniform,
)


_DTYPE_MAP = {
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
}


class UniformLinear(nn.Module):
    """
    冻结权重的均匀量化线性层。

    创建时：
        原始浮点权重 → 量化状态。

    前向时：
        整数编号 → 重建浮点权重 → F.linear。

    保存的主要张量：
        qweight：
            uint8，形状为
            [out_features, groups_per_row, group_size]。

        scales：
            float32，每组的量化步长。
            形状为 [out_features, groups_per_row, 1]。

        offsets：
            float32，每组的浮点偏移。
            形状与 scales 一致。

        bias：
            原始浮点偏置，或 None。

    当前使用普通浮点矩阵乘法。
    整数编号尚未进行实际低 bit 打包。
    """

    def __init__(
        self,
        state: dict,
        bias: torch.Tensor | None = None,
    ):
        super().__init__()

        # 分组信息只包含形状和整数配置。
        self.group_info = dict(state["group_info"])

        self.out_features, self.in_features = (
            self.group_info["original_shape"]
        )

        self.group_size = self.group_info["group_size"]
        self.n_bits = state["n_bits"]
        self.original_dtype = state["original_dtype"]

        # 注册为 buffer，而不是可训练 Parameter。
        # clone 使当前层独立持有这些张量。
        self.register_buffer(
            "qweight",
            state["qweight"].detach().clone(),
        )

        self.register_buffer(
            "scales",
            state["scales"].detach().clone().float(),
        )

        self.register_buffer(
            "offsets",
            state["offsets"].detach().clone().float(),
        )

        if bias is not None:
            if tuple(bias.shape) != (self.out_features,):
                raise ValueError(
                    f"bias 形状应为 {(self.out_features,)}，"
                    f"实际为 {tuple(bias.shape)}。"
                )

            saved_bias = bias.detach().clone().to(
                device=self.qweight.device,
                dtype=self.original_dtype,
            )
        else:
            saved_bias = None

        self.register_buffer("bias", saved_bias)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        n_bits: int = 4,
        group_size: int = 128,
    ):
        """
        根据已有的 nn.Linear 创建量化线性层。

        不修改传入的原始层。
        """
        if not isinstance(linear, nn.Linear):
            raise TypeError(
                "linear 必须是 torch.nn.Linear。"
            )

        # 仅在创建量化层时执行一次量化。
        state = quantize_uniform(
            linear.weight.detach(),
            n_bits=n_bits,
            group_size=group_size,
        )

        quantized_layer = cls(
            state=state,
            bias=linear.bias,
        )

        # 保留原始层的 train/eval 状态。
        quantized_layer.train(linear.training)

        return quantized_layer

    def dequantize_weight(
        self,
        dtype=None,
    ):
        """
        重建二维浮点权重。

        dtype=None：
            使用原始权重的浮点类型。

        返回形状：
            [out_features, in_features]
        """
        state = {
            "qweight": self.qweight,
            "scales": self.scales,
            "offsets": self.offsets,
            "group_info": self.group_info,
            "original_dtype": self.original_dtype,
        }

        return dequantize_uniform(
            state,
            dtype=dtype,
        )

    @property
    def weight(self):
        """
        提供按需重建的 weight 属性。

        访问时临时生成浮点权重，
        不长期保存一份完整浮点权重。
        """
        return self.dequantize_weight()

    def forward(
        self,
        inputs: torch.Tensor,
    ):
        """
        输入：
            [..., in_features]

        输出：
            [..., out_features]
        """
        if (
            inputs.ndim == 0
            or inputs.shape[-1] != self.in_features
        ):
            raise ValueError(
                f"输入最后一维应为 {self.in_features}，"
                f"实际形状为 {tuple(inputs.shape)}。"
            )

        if inputs.device != self.qweight.device:
            raise RuntimeError(
                f"输入位于 {inputs.device}，"
                f"量化层位于 {self.qweight.device}。"
                "请先将输入和层移动到同一设备。"
            )

        # 使用当前输入的浮点类型进行矩阵乘法。
        reconstructed_weight = self.dequantize_weight(
            dtype=inputs.dtype,
        )

        bias = self.bias

        if bias is not None:
            bias = bias.to(dtype=inputs.dtype)

        # 参数被冻结，但这里仍允许梯度传回 inputs。
        return F.linear(
            inputs,
            reconstructed_weight,
            bias,
        )

    def get_extra_state(self):
        """
        将非张量配置一并写入 state_dict。

        Tensor buffer 由 PyTorch 自动保存；
        位宽、分组信息和原始 dtype 在这里保存。
        """
        return {
            "n_bits": self.n_bits,
            "group_info": dict(self.group_info),
            "original_dtype": str(self.original_dtype),
        }

    def set_extra_state(self, state):
        """加载 state_dict 中的非张量配置。"""
        if state["group_info"] != self.group_info:
            raise ValueError(
                "保存的分组配置与当前层不同，"
                "请使用相同的维度和分组方式创建层。"
            )

        self.n_bits = state["n_bits"]
        self.original_dtype = _DTYPE_MAP[
            state["original_dtype"]
        ]

    def extra_repr(self):
        """控制 print(layer) 显示的信息。"""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"n_bits={self.n_bits}, "
            f"group_size={self.group_size}, "
            f"bias={self.bias is not None}"
        )