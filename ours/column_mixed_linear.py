"""列按位宽重排、区段按 group_size 对齐的码本模拟量化层。"""

import math
from collections import Counter
from collections.abc import Mapping
from numbers import Integral

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantization.codebook_rows import (codebook_row_ranges, encode_row_codebooks,
                                        lookup_row_codebooks, validate_codebook_rows)
from quantization.grouping import group_weight


def _layout_plan(bits, group_size):
    """纯列布局：低位宽在左，位宽相同则保留原始列相对顺序。"""
    if (isinstance(group_size, bool) or not isinstance(group_size, Integral)
            or group_size < 1):
        raise ValueError("group_size 必须为正整数。")
    if not bits or any(
        isinstance(bit, bool) or not isinstance(bit, Integral) or not 1 <= bit <= 8
        for bit in bits
    ):
        raise ValueError("列位宽必须是非空的 1 到 8 的整数序列。")
    counts = Counter(bits)
    if any(count % group_size for count in counts.values()):
        raise ValueError(
            "每种位宽的列数必须被 group_size 整除；"
            "请在分配器中设置 column_alignment=group_size。"
        )
    permutation = sorted(range(len(bits)), key=lambda index: (bits[index], index))
    inverse = [0] * len(bits)
    for new_index, old_index in enumerate(permutation):
        inverse[old_index] = new_index
    sections, start = [], 0
    for bit in sorted(counts):
        stop = start + counts[bit]
        sections.append((int(bit), start, stop))
        start = stop
    return permutation, inverse, tuple(sections)


def _make_layout(column_bits, in_features, device, group_size):
    bits = torch.as_tensor(column_bits)
    integers = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if bits.ndim != 1 or bits.numel() != in_features or bits.dtype not in integers:
        raise ValueError("column_bits 应是 [in_features] 的整数 Tensor 或序列。")
    permutation, inverse, sections = _layout_plan(
        bits.detach().cpu().tolist(), group_size
    )
    return (
        bits.to(device=device, dtype=torch.uint8).clone(),
        torch.tensor(permutation, device=device, dtype=torch.long),
        torch.tensor(inverse, device=device, dtype=torch.long),
        sections,
    )


def _validate_weight(weight, group_size):
    if (not isinstance(weight, torch.Tensor) or weight.ndim != 2
            or weight.numel() == 0 or not weight.is_floating_point()):
        raise ValueError("weight 必须为非空二维浮点 Tensor。")
    if (isinstance(group_size, bool) or not isinstance(group_size, Integral)
            or group_size < 1 or weight.shape[1] % group_size):
        raise ValueError("group_size 必须为正整数并整除 in_features。")
    if not torch.isfinite(weight).all().item():
        raise ValueError("weight 包含 NaN/Inf。")


def _weight_groups(weight, group_size):
    _validate_weight(weight, group_size)
    grouped, _ = group_weight(weight.detach().float(), int(group_size))
    return grouped


@torch.no_grad()
def normalized_weight_for_codebooks(weight, column_bits, group_size=128):
    """
    输入原始列顺序的权重和列位宽。
    返回 {bit: normalized_segment}，各值为 [out_features, num_columns_of_bit]。
    先低到高重排列，再按行内 group_size 归一化；分组不会跨位宽边界。
    每个位宽的归一化数据由调用方按输出行区间切分，分别拟合 2**bit 个码本中心。
    与旧版接口不同：必须传 column_bits，返回的是按位宽分开的字典。
    """
    _validate_weight(weight, group_size)
    _, permutation, _, sections = _make_layout(
        column_bits, weight.shape[1], weight.device, group_size
    )
    reordered = weight.detach().index_select(1, permutation)
    grouped = _weight_groups(reordered, group_size)
    base = grouped.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(base > 0, base, torch.ones_like(base))
    normalized = (grouped / safe).clamp(-1, 1).reshape(weight.shape)
    return {
        bit: normalized[:, start:stop].contiguous()
        for bit, start, stop in sections
    }


class ColumnMixedPrecisionClipping(nn.Module):
    """
    内部权重和列标签均须已按位宽升序排列。
    每个区段宽度可被 group_size 整除，每个裁剪组只含一种位宽。
    归一化码本固定，每个行内组的 clip_ratio 独立可学习。
    codebook_rows=-1整矩阵共享；正整数按连续输出行使用不同码本。
    本次反向把离散索引视为固定，梯度通过尺度传播，不使用 STE。
    """

    def __init__(
        self, weight, column_bits, codebooks, *,
        group_size=128, min_clip_ratio=0.05,
        init_clip_ratio=1.0, chunk_size=262144,
        codebook_rows=-1,
    ):
        super().__init__()
        grouped = _weight_groups(weight, group_size)
        bits, _, _, sections = _make_layout(
            column_bits, weight.shape[1], weight.device, group_size
        )
        if (bits[1:] < bits[:-1]).any().item():
            raise ValueError("内部裁剪层要求列已按位宽升序排列。")
        if not isinstance(codebooks, Mapping):
            raise TypeError("codebooks 应为 {bit: centers} 映射。")
        if any(isinstance(bit, bool) or not isinstance(bit, Integral)
               for bit in codebooks):
            raise ValueError("码本键必须为整数位宽。")
        if (isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral)
                or chunk_size < 1):
            raise ValueError("chunk_size 必须为正整数。")
        if not (math.isfinite(min_clip_ratio) and math.isfinite(init_clip_ratio)
                and 0 < min_clip_ratio <= init_clip_ratio <= 1):
            raise ValueError("应满足 0 < min_clip_ratio <= init_clip_ratio <= 1。")

        self.out_features, self.in_features = map(int, weight.shape)
        self.codebook_rows = validate_codebook_rows(codebook_rows)
        self.codebook_row_ranges = codebook_row_ranges(self.out_features, self.codebook_rows)
        self.group_size = int(group_size)
        self.n_groups = self.in_features // self.group_size
        self.min_clip_ratio = float(min_clip_ratio)
        self.chunk_size = int(chunk_size)
        self.sections = sections
        self.bitwidths = tuple(bit for bit, _, _ in sections)
        # 可从父层原列位宽表导出，不重复写入 state_dict。
        self.register_buffer("column_bits", bits, persistent=False)
        self.register_buffer(
            "base_scales", grouped.abs().amax(dim=-1, keepdim=True).clone()
        )
        self.clip_ratio = nn.Parameter(
            torch.full_like(self.base_scales, float(init_clip_ratio))
        )
        for bit in self.bitwidths:
            if bit not in codebooks:
                raise KeyError(f"缺少 {bit} bit 码本。")
            centers = torch.as_tensor(codebooks[bit])
            expected_shape = ((2**bit,) if self.codebook_rows == -1 else
                              (len(self.codebook_row_ranges), 2**bit))
            if (tuple(centers.shape) != expected_shape
                    or not centers.is_floating_point()):
                raise ValueError(f"{bit} bit 码本形状应为 {expected_shape}。")
            if (not torch.isfinite(centers).all().item()
                    or (centers[..., 1:] < centers[..., :-1]).any().item()
                    or (centers.abs() > 1 + 1e-6).any().item()):
                raise ValueError("码本中心必须有限、升序且位于 [-1, 1]。")
            self.register_buffer(
                f"codebook_{bit}",
                centers.detach().to(
                    device=weight.device, dtype=torch.float32
                ).clone().clamp_(-1, 1),
            )

    def clipping_parameters(self):
        return (self.clip_ratio,)

    @torch.no_grad()
    def project_(self):
        if not torch.isfinite(self.clip_ratio).all().item():
            raise ValueError("裁剪参数出现 NaN/Inf。")
        self.clip_ratio.clamp_(self.min_clip_ratio, 1.0)
        return self

    def effective_scales(self):
        return self.base_scales.float() * self.clip_ratio.float().clamp(
            self.min_clip_ratio, 1.0
        )

    def forward(self, weight, *, return_codes=False):
        """weight 和返回权重均为重排顺序；可额外返回三维组内 uint8 索引。"""
        if (not isinstance(weight, torch.Tensor) or not weight.is_floating_point()
                or tuple(weight.shape) != (self.out_features, self.in_features)):
            raise ValueError("weight 必须与构造时同形状。")
        if weight.device != self.base_scales.device:
            raise ValueError("weight 与量化层必须位于同一设备。")
        scales = self.effective_scales()
        shape = (self.out_features, self.n_groups, self.group_size)
        with torch.no_grad():
            safe = torch.where(scales > 0, scales, torch.ones_like(scales))
            normalized = (
                weight.detach().float().reshape(shape) / safe
            ).clamp(-1, 1).reshape(self.out_features, self.in_features)
            selected_centers = torch.empty_like(normalized)
            all_codes = (
                torch.empty_like(normalized, dtype=torch.uint8)
                if return_codes else None
            )
            for bit, start, stop in self.sections:
                centers = getattr(self, f"codebook_{bit}").float()
                values = normalized[:, start:stop]
                codes = encode_row_codebooks(values, centers, codebook_rows=self.codebook_rows,
                                             chunk_size=self.chunk_size)
                selected_centers[:, start:stop].copy_(lookup_row_codebooks(
                    codes, centers, codebook_rows=self.codebook_rows))
                if all_codes is not None:
                    all_codes[:, start:stop].copy_(codes)

        fake_weight = (
            selected_centers.reshape(shape) * scales
        ).reshape(self.out_features, self.in_features).to(dtype=weight.dtype)
        if return_codes:
            return fake_weight, all_codes.reshape(shape)
        return fake_weight


class ColumnMixedPrecisionLinear(nn.Module):
    """
    构造时接收原始权重和原列顺序的位宽表，内部保存重排后的冻结权重。
    forward 对输入同步重排列，仅学习每个同位宽组的裁剪参数。
    export_quantized_weight 默认恢复原始列顺序。
    to_inference 生成普通浮点 nn.Linear；不包含位打包或整数内核。
    """

    def __init__(
        self, weight, column_bits, codebooks, bias=None, *,
        group_size=128, min_clip_ratio=0.05,
        init_clip_ratio=1.0, chunk_size=262144,
        codebook_rows=-1,
    ):
        super().__init__()
        _validate_weight(weight, group_size)
        self.out_features, self.in_features = map(int, weight.shape)
        bits, permutation, inverse, sections = _make_layout(
            column_bits, self.in_features, weight.device, group_size
        )
        self.register_buffer("column_bits", bits)
        self.register_buffer("permutation", permutation, persistent=False)
        self.register_buffer("inverse_permutation", inverse, persistent=False)
        self._sections = sections

        reordered = weight.detach().index_select(1, permutation).contiguous()
        self.weight = nn.Parameter(reordered, requires_grad=False)
        self.clipping = ColumnMixedPrecisionClipping(
            self.weight, bits.index_select(0, permutation), codebooks,
            group_size=group_size, min_clip_ratio=min_clip_ratio,
            init_clip_ratio=init_clip_ratio, chunk_size=chunk_size,
            codebook_rows=codebook_rows,
        )
        if bias is None:
            self.register_parameter("bias", None)
        else:
            if (not isinstance(bias, torch.Tensor) or bias.ndim != 1
                    or bias.numel() != self.out_features
                    or not bias.is_floating_point()
                    or bias.device != weight.device or bias.dtype != weight.dtype
                    or not torch.isfinite(bias).all().item()):
                raise ValueError("bias 应有限、与 weight 同 dtype/设备且长度为 out_features。")
            self.bias = nn.Parameter(bias.detach(), requires_grad=False)
        self.register_load_state_dict_post_hook(self._refresh_layout_after_load)

    @torch.no_grad()
    def _refresh_layout_after_load(self, module, incompatible_keys):
        bits, permutation, inverse, sections = _make_layout(
            self.column_bits, self.in_features, self.weight.device, self.group_size
        )
        if sections != self._sections:
            raise RuntimeError("加载状态的各位宽列数与构造配置不同，请按源配置重建模块。")
        self.permutation.copy_(permutation)
        self.inverse_permutation.copy_(inverse)
        self.clipping.column_bits.copy_(bits.index_select(0, permutation))

    @classmethod
    def from_linear(
        cls, linear, column_bits, codebooks, *,
        group_size=128, min_clip_ratio=0.05,
        init_clip_ratio=1.0, chunk_size=262144,
        codebook_rows=-1,
    ):
        if not isinstance(linear, nn.Linear):
            raise TypeError("linear 必须为 nn.Linear。")
        result = cls(
            linear.weight, column_bits, codebooks, bias=linear.bias,
            group_size=group_size, min_clip_ratio=min_clip_ratio,
            init_clip_ratio=init_clip_ratio, chunk_size=chunk_size,
            codebook_rows=codebook_rows,
        )
        result.train(linear.training)
        return result

    @property
    def group_size(self):
        return self.clipping.group_size

    @property
    def codebook_rows(self):
        return self.clipping.codebook_rows

    def clipping_parameters(self):
        return self.clipping.clipping_parameters()

    def project_clipping_(self):
        self.clipping.project_()
        return self

    def forward(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or inputs.ndim < 1
                or inputs.shape[-1] != self.in_features):
            raise ValueError("输入的最后一维必须等于 in_features。")
        inputs_reordered = inputs.index_select(-1, self.permutation)
        fake_weight = self.clipping(self.weight)
        return F.linear(inputs_reordered, fake_weight, self.bias)

    @torch.no_grad()
    def export_quantized_weight(self, *, return_codes=False, column_order="original"):
        """
        column_order: original 或 reordered。
        return_codes=True 时额外返回同列顺序的二维 uint8 索引 [out, in]。
        """
        if column_order not in ("original", "reordered"):
            raise ValueError("column_order 应为 original 或 reordered。")
        result = self.clipping(self.weight, return_codes=return_codes)
        if return_codes:
            weight, codes = result
            codes = codes.reshape(self.out_features, self.in_features)
        else:
            weight = result
        if column_order == "original":
            weight = weight.index_select(1, self.inverse_permutation)
            if return_codes:
                codes = codes.index_select(1, self.inverse_permutation)
        return (weight, codes) if return_codes else weight

    @torch.no_grad()
    def to_inference(self):
        result = nn.Linear(
            self.in_features, self.out_features, bias=self.bias is not None,
            device=self.weight.device, dtype=self.weight.dtype,
        )
        result.weight.copy_(self.export_quantized_weight(column_order="original"))
        if self.bias is not None:
            result.bias.copy_(self.bias)
        result.requires_grad_(False)
        result.train(self.training)
        return result

    def get_layout_metadata(self):
        return {
            "column_bits_original": self.column_bits.detach().cpu().tolist(),
            "permutation_rule": "stable ascending bitwidth",
            "group_size": self.group_size,
            "codebook_rows": self.codebook_rows,
            "codebooks_per_bit": len(self.clipping.codebook_row_ranges),
            "sections": [
                {"bit": bit, "start": start, "stop": stop,
                 "num_columns": stop - start,
                 "groups_per_row": (stop - start) // self.group_size}
                for bit, start, stop in self._sections
            ],
            "packed": False,
        }

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"column_bits={self.clipping.bitwidths}, group_size={self.group_size}, "
            f"reordered=True, bias={self.bias is not None}"
        )

