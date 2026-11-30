"""将 Transformer block 内的线性层替换为 UniformLinear。"""

import torch
import torch.nn as nn

from quantization.uniform import quantize_uniform
from quantization.uniform_linear import UniformLinear


# 当前已下载模型对应的 Transformer block 路径。
_BLOCK_PATHS = {
    "llama": "model.layers",
    "qwen2": "model.layers",
    "opt": "model.decoder.layers",
}


_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}


def _collect_linear_names(model: nn.Module):
    """
    收集 Transformer block 内的线性层名称。

    只返回字符串名称，不长期保存原始层对象。

    返回：
        block_path：
            Transformer blocks 的路径。

        names：
            待替换线性层的完整名称列表。
    """
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)

    if model_type not in _BLOCK_PATHS:
        raise ValueError(
            f"暂不支持 model_type={model_type!r}。"
            f"当前支持：{tuple(_BLOCK_PATHS)}"
        )

    block_path = _BLOCK_PATHS[model_type]

    # 提前检查模型结构与预期路径是否一致。
    model.get_submodule(block_path)

    prefix = block_path + "."
    names = []

    # 保留共享模块的所有访问路径。
    for name, module in model.named_modules(
        remove_duplicate=False,
    ):
        if not name.startswith(prefix):
            continue

        if isinstance(module, UniformLinear):
            raise ValueError(
                f"{name} 已经是 UniformLinear。"
                "重新运行不同量化配置时，"
                "请先重新加载原始浮点模型。"
            )

        if isinstance(module, nn.Linear):
            names.append(name)

    if not names:
        raise ValueError(
            f"在 {block_path} 内没有找到 nn.Linear。"
        )

    return block_path, names


@torch.no_grad()
def quantize_model_uniform(
    model: nn.Module,
    n_bits: int = 4,
    group_size: int = 128,
    quant_device: str | torch.device = "cpu",
    verbose: bool = True,
):
    """
    原地替换模型中的目标线性层。

    参数：
        model：
            已加载的原始模型。
            当前支持 Llama、Qwen2/Qwen2.5、OPT。

        n_bits：
            量化位宽，支持 2～8 bit。

        group_size：
            每组权重数量，必须整除各目标层的输入维度。
            -1 表示每个输出通道整行作为一组。

        quant_device：
            执行权重量化计算的设备，默认 CPU。

            量化完成后，新层会放回原层所在设备。
            因此，输入模型在 CPU 时，默认流程都在 CPU 上。

        verbose：
            是否打印替换进度。

    返回：
        report：
            只包含字符串、整数、列表等元数据的字典。
            不保存原始层对象或权重张量。

    注意：
        此函数原地修改 model，不复制整份模型。
        此函数不执行模型前向传播，也不读取数据集。
    """
    if (
        not isinstance(n_bits, int)
        or isinstance(n_bits, bool)
    ):
        raise TypeError("n_bits 必须是整数。")

    if not 2 <= n_bits <= 8:
        raise ValueError("当前支持 2～8 bit。")

    if (
        not isinstance(group_size, int)
        or isinstance(group_size, bool)
    ):
        raise TypeError("group_size 必须是整数。")

    if group_size != -1 and group_size <= 0:
        raise ValueError(
            "group_size 必须大于 0，或等于 -1。"
        )

    work_device = torch.device(quant_device)

    if work_device.type not in {"cpu", "cuda"}:
        raise ValueError(
            "quant_device 当前支持 CPU 或 CUDA。"
        )

    block_path, names = _collect_linear_names(model)

    # 在修改模型之前，先检查所有目标层的基本条件。
    for name in names:
        layer = model.get_submodule(name)

        if layer.weight.is_meta:
            raise ValueError(
                f"{name} 的权重仍在 meta 设备上，"
                "需要先加载实际权重。"
            )

        if layer.weight.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(
                f"{name} 的权重类型为 {layer.weight.dtype}，"
                "需要 float16、bfloat16 或 float32。"
            )

        effective_group_size = (
            layer.in_features
            if group_size == -1
            else group_size
        )

        assert (
            layer.in_features % effective_group_size == 0
        ), (
            f"{name}：输入维度 {layer.in_features} "
            f"不能被 group_size={effective_group_size} 整除。"
        )

    # 删除预检查循环中最后一个旧层的局部引用。
    del layer

    records = []
    quantized_weight_count = 0

    # 这里只缓存“新量化层”，用于保留共享模块关系。
    # 不缓存旧的浮点层对象。
    converted_layers = {}

    total = len(names)

    for index, name in enumerate(names, start=1):
        old_layer = model.get_submodule(name)

        if isinstance(old_layer, UniformLinear):
            # 共享父模块可能导致其他路径已同步完成替换。
            new_layer = old_layer

        elif id(old_layer) in converted_layers:
            # 同一个原始 Linear 被多个路径共同引用：
            # 这些路径继续使用同一个新量化层。
            new_layer = converted_layers[id(old_layer)]

        else:
            original_device = old_layer.weight.device

            # 只将当前层的权重送到量化计算设备。
            # 不移动或复制整份模型。
            working_weight = old_layer.weight.detach().to(
                device=work_device,
            )

            state = quantize_uniform(
                working_weight,
                n_bits=n_bits,
                group_size=group_size,
            )

            del working_weight

            # UniformLinear 会独立持有量化状态和偏置。
            new_layer = UniformLinear(
                state=state,
                bias=old_layer.bias,
            )

            # 新层已复制所需张量，释放临时状态字典。
            del state

            # 只移动设备，不改变 scales/offsets 的浮点类型。
            new_layer.to(device=original_device)

            # 保留原始层的 train/eval 状态。
            new_layer.train(old_layer.training)

            converted_layers[id(old_layer)] = new_layer

            quantized_weight_count += (
                old_layer.weight.numel()
            )

        # 原地替换模型树中的目标模块。
        model.set_submodule(
            name,
            new_layer,
            strict=True,
        )

        # 记录普通元数据，不保留旧层或浮点权重。
        records.append({
            "name": name,
            "in_features": new_layer.in_features,
            "out_features": new_layer.out_features,
            "n_bits": new_layer.n_bits,
            "group_size": new_layer.group_size,
            "device": str(new_layer.qweight.device),
            "original_dtype": str(new_layer.original_dtype),
        })

        if verbose:
            print(
                f"[{index}/{total}] {name} "
                f"-> UniformLinear("
                f"{new_layer.in_features}, "
                f"{new_layer.out_features}, "
                f"{new_layer.n_bits} bit, "
                f"group_size={new_layer.group_size})"
            )

        # 模型已持有新层。
        # 删除当前循环的局部引用，便于回收旧层。
        del old_layer, new_layer

    return {
        "method": "uniform_rtn",
        "model_type": model.config.model_type,
        "block_path": block_path,
        "n_bits": n_bits,
        "group_size": group_size,
        "quant_device": str(work_device),
        "num_replaced": len(records),
        "num_unique_layers": len(converted_layers),
        "num_quantized_weights": quantized_weight_count,
        "layers": records,
    }