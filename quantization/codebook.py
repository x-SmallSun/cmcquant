"""通用标量码本编码、解码与模拟量化。"""

import torch


__all__ = [
    "encode_scalar",
    "decode_scalar",
    "fake_quantize_scalar",
]

_FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)

_INDEX_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _check_float_tensor(value, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype not in _FLOAT_DTYPES
        or value.device.type not in ("cpu", "cuda")
    ):
        raise TypeError(
            f"{name} 必须是 CPU/CUDA 上的 "
            "FP16、BF16、FP32 或 FP64 张量。"
        )

    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} 包含 NaN 或 inf。")


def _check_codebook(codebook):
    _check_float_tensor(codebook, "codebook")

    if (
        codebook.ndim != 1
        or not 1 <= codebook.numel() <= 256
    ):
        raise ValueError(
            "codebook 必须是一维张量，"
            "码字数量为 1～256。"
        )


@torch.no_grad()
def encode_scalar(
    values,
    codebook,
    *,
    chunk_size=65536,
):
    """
    将每个标量映射到距离最近的码本中心。

    values：
        任意形状的浮点 Tensor。

    codebook：
        [K]，与 values 位于同一设备。
        不要求排序。
        距离相同时选择较小的索引。

    返回：
        与 values 形状相同的 torch.uint8 索引。

    uint8 只是当前索引容器，尚未进行位打包。
    本函数不修改输入，也不对离散索引求梯度。
    """
    _check_float_tensor(values, "values")
    _check_codebook(codebook)

    if values.device != codebook.device:
        raise ValueError(
            "values 与 codebook 必须在同一设备。"
        )

    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError(
            "chunk_size 必须是正整数。"
        )

    # 半精度输入使用 FP32 比较距离。
    # 如果输入或码本为 FP64，则保留 FP64。
    comparison_dtype = (
        torch.float64
        if torch.float64 in (
            values.dtype,
            codebook.dtype,
        )
        else torch.float32
    )

    centers = codebook.detach().to(
        dtype=comparison_dtype
    )
    flat_values = values.detach().reshape(-1)

    flat_codes = torch.empty(
        flat_values.numel(),
        dtype=torch.uint8,
        device=values.device,
    )

    for start in range(
        0,
        flat_values.numel(),
        chunk_size,
    ):
        end = min(
            start + chunk_size,
            flat_values.numel(),
        )

        current = flat_values[start:end].to(
            dtype=comparison_dtype
        )

        # [N_chunk, 1] - [1, K]
        # 得到每个数值与所有码本中心的距离。
        #
        # 标量情况下，绝对距离和平方距离
        # 具有相同的最近邻。
        distances = (
            current.unsqueeze(1)
            - centers.unsqueeze(0)
        ).abs()

        nearest = distances.argmin(dim=1)

        flat_codes[start:end].copy_(
            nearest.to(torch.uint8)
        )

    return flat_codes.reshape(values.shape)


def decode_scalar(
    codes,
    codebook,
    *,
    dtype=None,
):
    """
    根据索引查表，恢复浮点数值。

    codes：
        任意形状的整数 Tensor。

    codebook：
        [K]，与 codes 位于同一设备。

    dtype：
        可选的输出 torch.dtype。
        None 表示沿用 codebook.dtype。

    返回：
        与 codes 形状相同的浮点 Tensor。

    此处保留对 codebook 的梯度。
    """
    _check_codebook(codebook)

    if (
        not isinstance(codes, torch.Tensor)
        or codes.dtype not in _INDEX_DTYPES
        or codes.device.type not in ("cpu", "cuda")
    ):
        raise TypeError(
            "codes 必须是 CPU/CUDA 上的整数索引张量。"
        )

    if codes.device != codebook.device:
        raise ValueError(
            "codes 与 codebook 必须在同一设备。"
        )

    if (
        dtype is not None
        and dtype not in _FLOAT_DTYPES
    ):
        raise TypeError(
            "dtype 应为浮点 torch.dtype，"
            "例如 torch.float32。"
        )

    if codes.numel() > 0:
        minimum = int(codes.min().item())
        maximum = int(codes.max().item())

        if (
            minimum < 0
            or maximum >= codebook.numel()
        ):
            raise ValueError(
                f"索引范围 [{minimum}, {maximum}] "
                "超出码本范围 "
                f"[0, {codebook.numel() - 1}]。"
            )

    # uint8 在原生索引中可能被当作掩码，
    # 这里明确转成整数位置索引 long。
    #
    # 不对 codebook 使用 detach，
    # 保留码本中心的梯度。
    reconstructed = codebook[
        codes.to(dtype=torch.long)
    ]

    if dtype is not None:
        reconstructed = reconstructed.to(
            dtype=dtype
        )

    return reconstructed


def fake_quantize_scalar(
    values,
    codebook,
    *,
    chunk_size=65536,
    return_codes=False,
):
    """
    编码后解码，得到模拟量化结果。

    返回值默认与 values 形状、dtype 相同。

    return_codes=True：
        返回 (重构值, 索引)。

    这里不使用 STE：
        - values 不通过离散索引获得梯度；
        - 可学习 codebook 通过查表重构获得梯度。

    后续裁剪/尺度参数应在外层参与重构计算。
    """
    codes = encode_scalar(
        values,
        codebook,
        chunk_size=chunk_size,
    )

    reconstructed = decode_scalar(
        codes,
        codebook,
        dtype=values.dtype,
    )

    if return_codes:
        return reconstructed, codes

    return reconstructed


def _self_check():
    """只使用 CPU 小张量进行检查。"""
    codebook = torch.tensor([
        -1.0,
        -0.25,
        0.2,
        1.0,
    ])

    values = torch.tensor([
        [-1.2, -0.5, 0.0],
        [0.3, 0.7, 1.5],
    ])

    expected_codes = torch.tensor(
        [
            [0, 1, 2],
            [2, 3, 3],
        ],
        dtype=torch.uint8,
    )

    reconstructed, codes = fake_quantize_scalar(
        values,
        codebook,
        chunk_size=2,
        return_codes=True,
    )

    assert torch.equal(codes, expected_codes)

    torch.testing.assert_close(
        reconstructed,
        codebook[expected_codes.long()],
    )

    # 非连续输入、不同分块大小。
    for chunk_size in (1, 4, 1024):
        actual = encode_scalar(
            values.t(),
            codebook,
            chunk_size=chunk_size,
        )

        assert torch.equal(
            actual,
            expected_codes.t(),
        )

    # 等距时选择第一个码字。
    tied = encode_scalar(
        torch.tensor([-0.5, 0.5]),
        torch.tensor([-1.0, 0.0, 1.0]),
    )

    assert torch.equal(
        tied,
        torch.tensor(
            [0, 1],
            dtype=torch.uint8,
        ),
    )

    # 检查输入精度与输出精度。
    for dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        actual, actual_codes = fake_quantize_scalar(
            values.to(dtype),
            codebook,
            return_codes=True,
        )

        assert actual.dtype == dtype
        assert torch.equal(
            actual_codes,
            expected_codes,
        )

    # 单中心码本。
    singleton = encode_scalar(
        values,
        torch.tensor([0.25]),
    )

    assert torch.equal(
        singleton,
        torch.zeros_like(singleton),
    )

    # 重复中心选择较小索引。
    duplicated = encode_scalar(
        torch.tensor([0.2]),
        torch.tensor([0.25, 0.25]),
    )

    assert duplicated.item() == 0

    # 空输入。
    empty = torch.empty(0, 3)

    assert (
        fake_quantize_scalar(empty, codebook).shape
        == empty.shape
    )

    # 码本中心应能获得梯度。
    learned_codebook = torch.tensor(
        [-1.0, 0.0, 1.0],
        requires_grad=True,
    )

    source = torch.tensor(
        [-0.9, 0.8, 0.9],
        requires_grad=True,
    )

    output = fake_quantize_scalar(
        source,
        learned_codebook,
    )
    output.sum().backward()

    torch.testing.assert_close(
        learned_codebook.grad,
        torch.tensor([1.0, 0.0, 2.0]),
    )

    assert source.grad is None

    # 越界索引应报错。
    try:
        decode_scalar(
            torch.tensor([4]),
            codebook,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("越界索引应报错。")

    print(
        "CPU 自检通过："
        "编码、解码、分块、dtype 和码本梯度。"
    )


if __name__ == "__main__":
    _self_check()