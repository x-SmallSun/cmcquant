"""1~8 bit 无符号码本索引的位打包；不依赖量化方法或模型结构。

格式为连续的 little-endian 位流：第 i 个索引从第 i*n_bits 位开始。
行和组不增加 padding；只有整个区段末尾可能存在不足一个字节的零填充。
"""

from numbers import Integral

import torch


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} 应为不小于 {minimum} 的整数。")
    return int(value)


def packed_num_bytes(count, n_bits):
    count = _integer(count, "count", 0)
    n_bits = _integer(n_bits, "n_bits", 1)
    if n_bits > 8:
        raise ValueError("当前索引位宽支持 1~8 bit。")
    return (count*n_bits+7)//8


@torch.no_grad()
def pack_codes(codes, n_bits, *, chunk_size=65536):
    """按逻辑展平顺序返回一维 uint8 位流，不修改输入。"""
    if (not isinstance(codes, torch.Tensor) or codes.dtype not in
            (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
        raise TypeError("codes 必须为整数 Tensor。")
    size = packed_num_bytes(codes.numel(), n_bits)
    chunk_size = _integer(chunk_size, "chunk_size", 8)//8*8
    flat = codes.detach().reshape(-1)
    if flat.numel() and (flat.min().item() < 0 or flat.max().item() >= 2**n_bits):
        raise ValueError("codes 超出了当前位宽的无符号范围。")
    result = torch.empty(size, device=flat.device, dtype=torch.uint8)
    for start in range(0, flat.numel(), chunk_size):
        values = flat[start:start+chunk_size]
        groups = (values.numel()+7)//8
        padded = torch.zeros(groups*8, device=flat.device, dtype=torch.int32)
        padded[:values.numel()].copy_(values)
        values = padded.reshape(groups, 8)
        packed = torch.zeros(groups, n_bits, device=flat.device, dtype=torch.uint8)
        for column in range(8):
            byte, shift = divmod(column*n_bits, 8)
            packed[:, byte].bitwise_or_(((values[:, column] << shift) & 255).to(torch.uint8))
            if shift+n_bits > 8:
                packed[:, byte+1].bitwise_or_((values[:, column] >> (8-shift)).to(torch.uint8))
        offset = start*n_bits//8
        count = min(packed.numel(), size-offset)
        result[offset:offset+count].copy_(packed.reshape(-1)[:count])
    return result


@torch.no_grad()
def unpack_codes(packed, n_bits, count, *, offset=0, chunk_size=65536):
    """读取连续 count 个索引，offset 以索引个数计，可跨行和字节边界。"""
    if not isinstance(packed, torch.Tensor) or packed.ndim != 1 or packed.dtype != torch.uint8:
        raise TypeError("packed 应为一维 uint8 Tensor。")
    count = _integer(count, "count", 0)
    offset = _integer(offset, "offset", 0)
    chunk_size = _integer(chunk_size, "chunk_size", 1)
    if packed_num_bytes(offset+count, n_bits) > packed.numel():
        raise ValueError("位流长度不足以读取指定范围。")
    result = torch.empty(count, device=packed.device, dtype=torch.uint8)
    for start in range(0, count, chunk_size):
        stop = min(start+chunk_size, count)
        positions = torch.arange(offset+start, offset+stop, device=packed.device)*n_bits
        byte, shift = positions//8, positions % 8
        lower = packed[byte].to(torch.int32) >> shift
        upper = packed[(byte+1).clamp_max(packed.numel()-1)].to(torch.int32) << (8-shift)
        upper = torch.where(byte+1 < packed.numel(), upper, 0)
        result[start:stop].copy_(((lower | upper) & (2**n_bits-1)).to(torch.uint8))
    return result
