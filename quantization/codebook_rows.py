"""共享码本的输出行区间及索引操作；不修改横向权重分组。"""

from numbers import Integral

import torch

from quantization.codebook import encode_scalar


def validate_codebook_rows(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or (value != -1 and value < 1):
        raise ValueError("codebook_rows 应为 -1（整矩阵共享）或正整数（每若干输出行共享）。")
    return int(value)


def codebook_row_ranges(out_features, codebook_rows=-1):
    codebook_rows = validate_codebook_rows(codebook_rows)
    if isinstance(out_features, bool) or not isinstance(out_features, Integral) or out_features < 1:
        raise ValueError("out_features 应为正整数。")
    step = out_features if codebook_rows == -1 else codebook_rows
    return tuple((start, min(start+step, out_features)) for start in range(0, out_features, step))


@torch.no_grad()
def encode_row_codebooks(values, centers, *, codebook_rows=-1, chunk_size=65536):
    """values 为二维；共享中心为[K]，分行中心为[ceil(out/rows),K]。"""
    ranges = codebook_row_ranges(values.shape[0], codebook_rows)
    if codebook_rows == -1:
        return encode_scalar(values.reshape(-1), centers, chunk_size=chunk_size).reshape(values.shape)
    result = torch.empty(values.shape, device=values.device, dtype=torch.uint8)
    for index, (start, stop) in enumerate(ranges):
        result[start:stop] = encode_scalar(values[start:stop].reshape(-1), centers[index],
                                            chunk_size=chunk_size).reshape(stop-start, values.shape[1])
    return result


def lookup_row_codebooks(codes, centers, *, codebook_rows=-1, row_start=0):
    """codes 为二维；row_start 是其首行在完整权重矩阵中的全局输出行号。"""
    if codebook_rows == -1:
        return centers[codes.long()]
    # 解码窗口可以跨越多个码本边界，无需令工作区行数与码本行数相等。
    rows = torch.arange(row_start, row_start+codes.shape[0], device=codes.device)//codebook_rows
    return centers[rows[:, None], codes.long()]
