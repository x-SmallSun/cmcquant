"""可变位宽、可变列配额的码本压缩推理层。

只存位流、码本、最终组尺度和可选列置换/bias，不保存原始 weight。
PyTorch 参考后端按输出行分块解码，再对各列区段做浮点 Linear。
这是压缩格式与数值实现，不承诺相对普通 GEMM 的加速。
"""

from numbers import Integral

import torch
import torch.nn as nn
import torch.nn.functional as F

from quantization.packing import pack_codes, packed_num_bytes, unpack_codes
from quantization.codebook_rows import codebook_row_ranges, lookup_row_codebooks, validate_codebook_rows


FORMAT = "cmcquant.codebook_linear.v2"
LEGACY_FORMAT = "cmcquant.codebook_linear.v1"
FLOAT_DTYPES = {str(dtype).removeprefix("torch."): dtype for dtype in
                (torch.float16, torch.bfloat16, torch.float32, torch.float64)}


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} 应为正整数。")
    return int(value)


def _dtype_name(dtype):
    name = str(dtype).removeprefix("torch.")
    if name not in FLOAT_DTYPES:
        raise ValueError(f"不支持的浮点 dtype: {dtype}")
    return name


class _CodebookSection(nn.Module):
    def __init__(self, out_features, data, device):
        super().__init__()
        self.n_bits = _positive(data["n_bits"], "n_bits")
        self.num_columns = _positive(data["num_columns"], "num_columns")
        self.group_size = _positive(data["group_size"], "group_size")
        self.codebook_rows = validate_codebook_rows(data.get("codebook_rows", -1))
        self.num_codebooks = len(codebook_row_ranges(out_features, self.codebook_rows))
        if self.n_bits > 8 or self.num_columns % self.group_size:
            raise ValueError("区段位宽应为1~8，列数须能被该区段 group_size 整除。")
        packed, centers, scales = (data[name] for name in ("packed_codes", "codebook", "scales"))
        if (not isinstance(packed, torch.Tensor) or packed.ndim != 1 or packed.dtype != torch.uint8
                or packed.numel() != packed_num_bytes(out_features*self.num_columns, self.n_bits)):
            raise ValueError("区段 packed_codes 的长度或类型不正确。")
        expected_ndim = 1 if self.codebook_rows == -1 else 2
        if (not isinstance(centers, torch.Tensor) or centers.ndim != expected_ndim
                or not centers.is_floating_point() or not 1 <= centers.shape[-1] <= 2**self.n_bits
                or (expected_ndim == 2 and centers.shape[0] != self.num_codebooks)):
            raise ValueError("共享码本应为[K]，分行码本应为[ceil(out/codebook_rows),K]，K不大于2**n_bits。")
        if (not isinstance(scales, torch.Tensor) or not scales.is_floating_point()
                or tuple(scales.shape) != (out_features, self.num_columns//self.group_size, 1)):
            raise ValueError("scales 应为 [out_features, num_columns/group_size, 1]。")
        centers = centers.detach().to(device=device, dtype=torch.float32, copy=True)
        scales = scales.detach().to(device=device, dtype=torch.float32, copy=True)
        if (not torch.isfinite(centers).all().item() or not torch.isfinite(scales).all().item()
                or (scales < 0).any().item()):
            raise ValueError("码本与尺度应有限，尺度应非负。")
        self.register_buffer("packed_codes", packed.detach().to(device=device, copy=True).contiguous())
        self.register_buffer("codebook", centers.contiguous())
        self.register_buffer("scales", scales.contiguous())
        # 非 2 的幂中心数也可编码；在导入边界检查无效编号，前向不重复扫描。
        if centers.shape[-1] < 2**self.n_bits:
            for start in range(0, out_features, 128):
                indices = unpack_codes(self.packed_codes, self.n_bits,
                                       min(128, out_features-start)*self.num_columns,
                                       offset=start*self.num_columns)
                if (indices >= centers.shape[-1]).any().item():
                    raise ValueError("位流包含超出实际码本长度的索引。")

    def _apply(self, function, recurse=True):
        # .half()/.bfloat16() 仅改变计算 dtype；量化尺度、中心继续精确保存为 FP32。
        originals = {name: self._buffers[name] for name in ("codebook", "scales")}
        result = super()._apply(function, recurse=recurse)
        for name, original in originals.items():
            self._buffers[name] = original.to(device=self._buffers[name].device, dtype=torch.float32)
        return result

    def decode_rows(self, start, stop, dtype):
        codes = unpack_codes(self.packed_codes, self.n_bits,
                             (stop-start)*self.num_columns, offset=start*self.num_columns)
        codes = codes.reshape(stop-start, self.num_columns)
        decoded = lookup_row_codebooks(codes, self.codebook, codebook_rows=self.codebook_rows,
                                       row_start=start).reshape(stop-start, -1, self.group_size)
        return (decoded*self.scales[start:stop]).reshape(stop-start, self.num_columns).to(dtype=dtype)

    def specification(self):
        return {"n_bits": self.n_bits, "num_columns": self.num_columns, "group_size": self.group_size,
                "codebook_rows": self.codebook_rows, "num_codebooks": self.num_codebooks}


class CodebookInferenceLinear(nn.Module):
    """
    sections 按物理列顺序提供任意数量的区段，每段有自己的位宽、列数和组大小。
    permutation[new_column] = original_column；None 表示原始顺序。
    推理层读取实际列配额，不依赖目标比例或评分方式。

    区段数据格式：{n_bits, num_columns, group_size, packed_codes, codebook, scales,
    codebook_rows=-1}。-1为一维共享码本；正整数为二维的分行码本表。
    每个区段可以指定自己的 codebook_rows，与临时解码 row_chunk_size 独立。
    from_codes() 接收未打包索引，from_payload() 恢复导出快照。
    """

    def __init__(self, out_features, sections, *, permutation=None, bias=None,
                 weight_dtype=torch.float32, row_chunk_size=128, accumulation_dtype=None):
        super().__init__()
        self.out_features = _positive(out_features, "out_features")
        self.row_chunk_size = _positive(row_chunk_size, "row_chunk_size")
        _dtype_name(weight_dtype)
        accumulation_dtype = accumulation_dtype or (torch.float64 if weight_dtype == torch.float64 else torch.float32)
        if accumulation_dtype not in (torch.float32, torch.float64):
            raise ValueError("accumulation_dtype 应为 float32 或 float64。")
        self.accumulation_dtype = accumulation_dtype
        sections = list(sections)
        if not sections:
            raise ValueError("至少需要一个非空位宽区段。")
        device = sections[0]["packed_codes"].device
        self.sections = nn.ModuleList([_CodebookSection(self.out_features, section, device) for section in sections])
        self.in_features = sum(section.num_columns for section in self.sections)
        if permutation is not None:
            permutation = torch.as_tensor(permutation, device=device)
            if (permutation.ndim != 1 or permutation.numel() != self.in_features
                    or permutation.dtype not in (torch.int32, torch.int64)):
                raise ValueError("permutation 应是长度为 in_features 的整数列置换。")
            expected = torch.arange(self.in_features, device=device)
            if not torch.equal(permutation.long().sort().values, expected):
                raise ValueError("permutation 必须恰好包含每个原始列一次。")
            permutation = (None if torch.equal(permutation.long(), expected) else
                           permutation.to(dtype=torch.int32 if self.in_features < 2**31 else torch.int64, copy=True))
        self.register_buffer("permutation", permutation)
        if bias is not None:
            if (not isinstance(bias, torch.Tensor) or not bias.is_floating_point()
                    or tuple(bias.shape) != (self.out_features,) or not torch.isfinite(bias).all().item()):
                raise ValueError("bias 应为有限、长度为 out_features 的浮点 Tensor。")
            bias = bias.detach().to(device=device, dtype=weight_dtype, copy=True)
        self.register_buffer("bias", bias)
        self.register_buffer("_dtype_anchor", torch.empty(0, device=device, dtype=weight_dtype))
        self.eval()

    @property
    def weight_dtype(self):
        return self._dtype_anchor.dtype

    @classmethod
    @torch.no_grad()
    def from_codes(cls, sections, *, permutation=None, bias=None, weight_dtype=torch.float32,
                   row_chunk_size=128, accumulation_dtype=None):
        """sections 的 codes 为 [out_features, num_columns] 整数 Tensor。"""
        packed, rows = [], None
        for section in sections:
            codes = section["codes"]
            if not isinstance(codes, torch.Tensor) or codes.ndim != 2 or min(codes.shape) < 1:
                raise ValueError("每段 codes 应为非空二维 Tensor。")
            rows = codes.shape[0] if rows is None else rows
            if codes.shape[0] != rows:
                raise ValueError("各区段的输出行数必须一致。")
            packed.append({"n_bits": section["n_bits"], "num_columns": codes.shape[1],
                           "group_size": section["group_size"],
                           "codebook_rows": section.get("codebook_rows", -1),
                           "packed_codes": pack_codes(codes, section["n_bits"]),
                           "codebook": section["codebook"], "scales": section["scales"]})
        if rows is None:
            raise ValueError("至少需要一个非空区段。")
        return cls(rows, packed, permutation=permutation, bias=bias, weight_dtype=weight_dtype,
                   row_chunk_size=row_chunk_size, accumulation_dtype=accumulation_dtype)

    def forward(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or not inputs.is_floating_point()
                or inputs.ndim < 1 or inputs.shape[-1] != self.in_features):
            raise ValueError("inputs 应是最后一维为 in_features 的浮点 Tensor。")
        if inputs.device != self._dtype_anchor.device:
            raise ValueError("inputs 与推理层应在同一设备。")
        reordered = inputs if self.permutation is None else inputs.index_select(-1, self.permutation)
        outputs = []
        for start in range(0, self.out_features, self.row_chunk_size):
            stop = min(start+self.row_chunk_size, self.out_features)
            accumulated, offset, output_dtype = None, 0, None
            for section in self.sections:
                weight = section.decode_rows(start, stop, self.weight_dtype)
                contribution = F.linear(reordered[..., offset:offset+section.num_columns], weight)
                output_dtype = contribution.dtype
                contribution = contribution.to(dtype=self.accumulation_dtype)
                accumulated = contribution if accumulated is None else accumulated+contribution
                offset += section.num_columns
            if self.bias is not None:
                accumulated = accumulated+self.bias[start:stop].to(dtype=self.accumulation_dtype)
            outputs.append(accumulated.to(dtype=output_dtype))
        return torch.cat(outputs, dim=-1)

    @torch.no_grad()
    def dequantize_weight(self, *, column_order="original"):
        """显式构造参考权重；返回值不会缓存到层中。"""
        if column_order not in ("original", "reordered"):
            raise ValueError("column_order 应为 original 或 reordered。")
        pieces = []
        for start in range(0, self.out_features, self.row_chunk_size):
            stop = min(start+self.row_chunk_size, self.out_features)
            pieces.append(torch.cat([section.decode_rows(start, stop, self.weight_dtype)
                                     for section in self.sections], dim=1))
        weight = torch.cat(pieces, dim=0)
        if column_order == "original" and self.permutation is not None:
            weight = weight.index_select(1, self.permutation.long().argsort())
        return weight

    def metadata(self):
        return {"format": FORMAT, "in_features": self.in_features, "out_features": self.out_features,
                "weight_dtype": _dtype_name(self.weight_dtype), "has_bias": self.bias is not None,
                "has_permutation": self.permutation is not None,
                "sections": [section.specification() for section in self.sections],
                "row_chunk_size": self.row_chunk_size,
                "accumulation_dtype": _dtype_name(self.accumulation_dtype),
                "backend": "pytorch_segmented_reference"}

    def storage_report(self):
        section_reports = []
        for section in self.sections:
            section_reports.append({**section.specification(),
                "column_fraction": section.num_columns/self.in_features,
                "index_bytes": section.packed_codes.numel(),
                "codebook_bytes": section.codebook.numel()*section.codebook.element_size(),
                "scale_bytes": section.scales.numel()*section.scales.element_size()})
        components = {name: sum(item[name] for item in section_reports)
                      for name in ("index_bytes", "codebook_bytes", "scale_bytes")}
        components["permutation_bytes"] = (0 if self.permutation is None else
                                             self.permutation.numel()*self.permutation.element_size())
        components["bias_bytes"] = 0 if self.bias is None else self.bias.numel()*self.bias.element_size()
        count = self.in_features*self.out_features
        total = sum(components.values())
        return {"storage": "bitpacked_codebook", "backend": "pytorch_segmented_reference",
                "packed": True, "weight_count": count, "sections": section_reports, **components,
                "tensor_bytes": total, "tensor_bits_per_weight_including_bias": 8*total/count,
                "average_index_bits": sum(s.n_bits*s.num_columns for s in self.sections)/self.in_features,
                "dense_weight_bytes": count*self._dtype_anchor.element_size(),
                "file_headers_included": False, "temporary_decoded_weights_included": False}

    @torch.no_grad()
    def export_payload(self, *, cpu=True):
        """独立快照，全部为普通字典和 Tensor，可供实验入口显式保存。"""
        return {"metadata": self.metadata(), "state_dict": {
            name: tensor.detach().to(device="cpu" if cpu else tensor.device, copy=True)
            for name, tensor in self.state_dict().items()}}

    @classmethod
    def from_payload(cls, payload, *, device=None, row_chunk_size=None):
        metadata, state = payload["metadata"], payload["state_dict"]
        if metadata["format"] not in (FORMAT, LEGACY_FORMAT):
            raise ValueError("不支持的码本推理层格式版本。")
        sections = [{**spec, **{key: state[f"sections.{index}.{key}"]
                                for key in ("packed_codes", "codebook", "scales")}}
                    for index, spec in enumerate(metadata["sections"])]
        result = cls(metadata["out_features"], sections, permutation=state.get("permutation"),
                     bias=state.get("bias"), weight_dtype=FLOAT_DTYPES[metadata["weight_dtype"]],
                     row_chunk_size=metadata["row_chunk_size"] if row_chunk_size is None else row_chunk_size,
                     accumulation_dtype=FLOAT_DTYPES[metadata["accumulation_dtype"]])
        if (result.in_features != metadata["in_features"]
                or (result.bias is not None) != metadata["has_bias"]
                or (result.permutation is not None) != metadata["has_permutation"]
                or state["_dtype_anchor"].dtype != result.weight_dtype):
            raise ValueError("元数据与状态中的形状、dtype、bias 或列置换不一致。")
        result.load_state_dict(state, strict=True)
        return result if device is None else result.to(device=device)

    def extra_repr(self):
        layout = [(s.n_bits, s.num_columns) for s in self.sections]
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"sections(bit,columns)={layout}, packed=True, dtype={self.weight_dtype}")
