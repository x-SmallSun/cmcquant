"""标量码本初始化：分位数初始化，以及一维 Lloyd K-means。"""

import math

import torch

from quantization.codebook import encode_scalar


__all__ = ["init_scalar_codebook"]

_FLOAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _positive_int(name, value):
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(f"{name} 必须是正整数。")


def _sample_values(values, max_samples, seed):
    """
    从所有组中采样标量，用于构建共享码本。

    大张量采用有放回抽样，
    避免生成长度为全部权重数量的 randperm。
    """
    flat = values.detach().reshape(-1)

    generator = torch.Generator(
        device="cpu"
    ).manual_seed(seed)

    sampled = flat.numel() > max_samples

    if sampled:
        indices = torch.randint(
            flat.numel(),
            (max_samples,),
            generator=generator,
            device="cpu",
        )

        flat = flat.index_select(
            0,
            indices.to(flat.device),
        )

    samples = flat.to(dtype=torch.float32)

    if not torch.isfinite(samples).all().item():
        raise ValueError(
            "采样值转换为 FP32 后出现 NaN 或 inf。"
        )

    return samples, sampled


def _assignment_errors(
    samples,
    centers,
    chunk_size,
):
    """
    返回最近邻索引，以及各样本的 FP64 平方误差。
    """
    labels = encode_scalar(
        samples,
        centers,
        chunk_size=chunk_size,
    ).long()

    errors = (
        samples.double()
        - centers[labels].double()
    ).square()

    return labels, errors


@torch.no_grad()
def init_scalar_codebook(
    values,
    n_bits=4,
    *,
    method="kmeans",
    max_iters=50,
    tol=1e-5,
    max_samples=262144,
    seed=0,
    chunk_size=65536,
    return_info=False,
):
    """
    根据一份标量数据初始化共享码本。

    values：
        任意形状的非空浮点 Tensor。

        本项目应传入一层 Linear 中各组归一化后的权重，
        例如 [O, G, S]，这些组共同构建一套码本。

        本函数不负责分组、归一化或裁剪。

    n_bits：
        1～8，对应 K = 2**n_bits 个码字。

    method：
        "quantile"：
            只按分位数初始化。

        "kmeans"：
            分位数初始化后，执行一维 Lloyd 迭代。

    max_samples：
        最多使用多少个采样标量。
        超出时采用有放回随机抽样；
        否则使用全部值。

    tol：
        相邻两轮已排序中心的最大绝对变化阈值。

    返回：
        默认返回 [K] 的 FP32 Tensor，
        位于 values.device。

        中心按升序排列。
        数据不足以形成 K 个不同簇时，允许重复码字。

        return_info=True：
            返回 (codebook, info)。

    info 中的 MSE 仅针对用于初始化的采样数据。
    初始化不修改 values，也不自动创建可学习 Parameter。
    """
    if (
        not isinstance(values, torch.Tensor)
        or values.dtype not in _FLOAT_DTYPES
        or values.device.type not in ("cpu", "cuda")
        or values.numel() == 0
    ):
        raise ValueError(
            "values 必须是 CPU/CUDA 上非空的浮点 Tensor。"
        )

    if not torch.isfinite(values).all().item():
        raise ValueError("values 包含 NaN 或 inf。")

    for name, value in (
        ("n_bits", n_bits),
        ("max_iters", max_iters),
        ("max_samples", max_samples),
        ("chunk_size", chunk_size),
    ):
        _positive_int(name, value)

    if n_bits > 8:
        raise ValueError(
            "当前索引容器支持 1～8 bit。"
        )

    if method not in ("quantile", "kmeans"):
        raise ValueError(
            "method 必须是 quantile 或 kmeans。"
        )

    if (
        not isinstance(tol, (int, float))
        or isinstance(tol, bool)
        or not math.isfinite(tol)
        or tol < 0
    ):
        raise ValueError(
            "tol 必须是有限的非负数。"
        )

    if (
        not isinstance(seed, int)
        or isinstance(seed, bool)
    ):
        raise TypeError("seed 必须是整数。")

    samples, sampled = _sample_values(
        values,
        max_samples,
        seed,
    )

    n_centers = 2**n_bits

    # 取每个等概率区间的中间分位数。
    # K=4 时：0.125、0.375、0.625、0.875。
    quantiles = (
        torch.arange(
            n_centers,
            device=samples.device,
            dtype=torch.float32,
        )
        + 0.5
    ) / n_centers

    centers = torch.quantile(
        samples,
        quantiles,
    )

    initial_centers = centers.clone()

    history = []
    n_iters = 0
    converged = None

    if method == "kmeans":
        converged = False
        samples_fp64 = samples.double()

        for _ in range(max_iters):
            # 第一步：分配每个样本所属的码本中心。
            labels, errors = _assignment_errors(
                samples,
                centers,
                chunk_size,
            )

            history.append(
                errors.mean().item()
            )

            # 第二步：累计每个簇的样本数量。
            counts = torch.bincount(
                labels,
                minlength=n_centers,
            )

            # 累计每个簇的样本数值总和。
            sums = torch.zeros(
                n_centers,
                device=samples.device,
                dtype=torch.float64,
            )

            sums.scatter_add_(
                0,
                labels,
                samples_fp64,
            )

            occupied = counts > 0
            updated = centers.clone()

            # 非空簇的新中心：
            # 所属样本的数值总和 / 样本数量。
            updated[occupied] = (
                sums[occupied]
                / counts[occupied].double()
            ).float()

            # 空簇用当前重建误差最大的样本重新设置中心。
            #
            # 若误差已全部为 0，则保留旧中心，
            # 避免无意义地移动。
            n_empty = int(
                (~occupied).sum().item()
            )

            if (
                n_empty > 0
                and errors.max().item() > 0
            ):
                count = min(
                    n_empty,
                    samples.numel(),
                )

                worst_indices = torch.topk(
                    errors,
                    k=count,
                    largest=True,
                    sorted=True,
                ).indices

                replacements = samples[
                    worst_indices
                ]

                if count < n_empty:
                    repeats = (
                        n_empty + count - 1
                    ) // count

                    replacements = (
                        replacements.repeat(repeats)
                    )

                updated[~occupied] = (
                    replacements[:n_empty]
                )

            # 排序只改变码字顺序，
            # 不改变它们能表示的数值集合。
            updated = updated.sort().values

            shift = (
                updated - centers
            ).abs().max().item()

            centers = updated
            n_iters += 1

            if shift <= tol:
                converged = True
                break

    # 最后再分配一次，统计返回码本对应的误差。
    _, final_errors = _assignment_errors(
        samples,
        centers,
        chunk_size,
    )

    history.append(
        final_errors.mean().item()
    )

    info = {
        "method": method,
        "n_bits": n_bits,
        "n_centers": n_centers,
        "n_input_values": values.numel(),
        "n_sampled_values": samples.numel(),
        "sampled_with_replacement": sampled,
        "seed": seed,
        "n_iters": n_iters,
        "converged": converged,
        "initial_centers": (
            initial_centers.cpu().tolist()
        ),
        "initial_mse": history[0],
        "final_mse": history[-1],
        "mse_history": history,
    }

    if return_info:
        return centers, info

    return centers