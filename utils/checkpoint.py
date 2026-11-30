"""恢复 CMCQuant 保存的 RTN 量化模型。"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import init_empty_weights
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
)

from quantization.uniform_linear import UniformLinear
from utils.model_utils import load_tokenizer


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

_BUFFER_DTYPES = {
    "qweight": torch.uint8,
    "scales": torch.float32,
    "offsets": torch.float32,
}


def read_quantization_config(checkpoint_dir):
    """读取并检查量化检查点的格式信息。"""
    checkpoint_dir = Path(
        checkpoint_dir
    ).expanduser().resolve()

    config_path = (
        checkpoint_dir / "quantization_config.json"
    )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError(
            "量化配置的顶层必须是字典。"
        )

    if metadata.get("format") != "cmcquant.uniform_rtn":
        raise ValueError(
            "不是支持的 CMCQuant RTN 检查点。"
        )

    if metadata.get("format_version") != 1:
        raise ValueError(
            "暂不支持该检查点格式版本。"
        )

    if metadata.get("packed", False):
        raise ValueError(
            "当前加载器只支持未打包的 uint8 编号。"
        )

    if metadata.get("model_dtype") not in _DTYPES:
        raise ValueError(
            "检查点的 model_dtype 不受支持。"
        )

    layers = metadata.get("layers")

    if not isinstance(layers, list) or not layers:
        raise ValueError(
            "检查点缺少量化层列表。"
        )

    return metadata


def _make_uniform_placeholder(
    linear,
    name,
    state_dict,
):
    """
    创建 UniformLinear 占位层。

    占位张量位于 meta 设备，只有形状和类型，
    不分配实际权重存储。
    """
    prefix = name + "."

    extra = state_dict[prefix + "_extra_state"]
    group_info = dict(extra["group_info"])

    original_shape = tuple(
        group_info["original_shape"]
    )

    expected_shape = (
        linear.out_features,
        linear.in_features,
    )

    if original_shape != expected_shape:
        raise ValueError(
            f"{name} 的检查点形状为 {original_shape}，"
            f"模型结构要求 {expected_shape}。"
        )

    group_size = group_info["group_size"]
    groups_per_row = group_info["groups_per_row"]

    if (
        group_size <= 0
        or groups_per_row <= 0
        or group_size * groups_per_row != linear.in_features
    ):
        raise ValueError(
            f"{name} 的分组信息不正确。"
        )

    expected_shapes = {
        "qweight": (
            linear.out_features,
            groups_per_row,
            group_size,
        ),
        "scales": (
            linear.out_features,
            groups_per_row,
            1,
        ),
        "offsets": (
            linear.out_features,
            groups_per_row,
            1,
        ),
    }

    placeholder_state = {}

    for key, expected_dtype in _BUFFER_DTYPES.items():
        saved_tensor = state_dict[prefix + key]

        if (
            not isinstance(saved_tensor, torch.Tensor)
            or saved_tensor.dtype != expected_dtype
        ):
            raise ValueError(
                f"{name}.{key} 的数据类型不正确。"
            )

        if tuple(saved_tensor.shape) != expected_shapes[key]:
            raise ValueError(
                f"{name}.{key} 的形状不正确。"
            )

        # 只创建形状和类型，不复制张量数据。
        placeholder_state[key] = torch.empty_like(
            saved_tensor,
            device="meta",
        )

    dtype_name = extra["original_dtype"].removeprefix(
        "torch."
    )

    placeholder_state.update({
        "group_info": group_info,
        "n_bits": extra["n_bits"],
        "original_dtype": _DTYPES[dtype_name],
    })

    # 原 Linear 的 bias 此时也是 meta 参数，或者为 None。
    return UniformLinear(
        state=placeholder_state,
        bias=linear.bias,
    )


def _restore_uniform_layers(
    model,
    state_dict,
    layer_records,
):
    """将模型骨架中的目标 Linear 改成量化占位层。"""
    converted_layers = {}

    for record in layer_records:
        name = record["name"]
        old_layer = model.get_submodule(name)

        if isinstance(old_layer, UniformLinear):
            continue

        if not isinstance(old_layer, nn.Linear):
            raise TypeError(
                f"{name} 应当是 nn.Linear，"
                f"实际是 {type(old_layer).__name__}。"
            )

        original_id = id(old_layer)

        # 保留模型原有的共享模块关系。
        if original_id not in converted_layers:
            converted_layers[original_id] = (
                _make_uniform_placeholder(
                    old_layer,
                    name,
                    state_dict,
                )
            )

        model.set_submodule(
            name,
            converted_layers[original_id],
            strict=True,
        )


def _check_materialized(model):
    """确认参数和 buffer 都已经具有实际存储。"""
    for name, parameter in model.named_parameters():
        if parameter.is_meta:
            raise RuntimeError(
                f"加载后仍有 meta 参数：{name}"
            )

    for name, buffer in model.named_buffers():
        if buffer.is_meta:
            raise RuntimeError(
                f"加载后仍有 meta buffer：{name}"
            )


def load_quantized_model_and_tokenizer(
    checkpoint_dir,
    *,
    device="cpu",
    attn_implementation=None,
    freeze=True,
    use_mmap=True,
):
    """
    从保存目录恢复 RTN 模型和分词器。

    默认：
        所有权重加载到 CPU。
        不重新读取原始浮点模型权重。
        不重新执行 RTN 量化。

    参数：
        checkpoint_dir：
            包含 model.pt、config.json 和
            quantization_config.json 的目录。

        device：
            cpu 或单个 cuda:N 设备。

        attn_implementation：
            None 时使用保存的注意力实现配置。

        freeze：
            是否冻结模型参数。

        use_mmap：
            是否通过内存映射读取 model.pt，
            按实际访问加载文件中的张量数据。

    返回：
        model, tokenizer
    """
    checkpoint_dir = Path(
        checkpoint_dir
    ).expanduser().resolve()

    metadata = read_quantization_config(
        checkpoint_dir
    )

    target_device = torch.device(device)

    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError(
            "device 只支持 cpu 或 cuda:N。"
        )

    if target_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用。")

        gpu_index = (
            0
            if target_device.index is None
            else target_device.index
        )

        if gpu_index >= torch.cuda.device_count():
            raise ValueError(
                "GPU 编号超出可见 GPU 范围。"
            )

        target_device = torch.device(
            f"cuda:{gpu_index}"
        )

    attention = (
        attn_implementation
        if attn_implementation is not None
        else metadata.get(
            "attn_implementation",
            "sdpa",
        )
    )

    if attention not in {"sdpa", "eager"}:
        raise ValueError(
            "attn_implementation 只支持 sdpa 或 eager。"
        )

    weights_path = (
        checkpoint_dir / metadata["weights_file"]
    )

    if not weights_path.is_file():
        raise FileNotFoundError(str(weights_path))

    # 分词器与网络配置均从检查点目录读取。
    tokenizer = load_tokenizer(
        str(checkpoint_dir)
    )

    config = AutoConfig.from_pretrained(
        str(checkpoint_dir),
        local_files_only=True,
        trust_remote_code=False,
    )

    if config.model_type != metadata["model_type"]:
        raise ValueError(
            "网络配置与量化配置的模型类型不同。"
        )

    # 始终先映射到 CPU。
    state_dict = torch.load(
        str(weights_path),
        map_location="cpu",
        weights_only=True,
        mmap=use_mmap,
    )

    # 参数放在 meta 上，只初始化模型骨架。
    # 小型 buffer 在 CPU 上初始化，
    # 保留那些不包含在 state_dict 中的非持久 buffer。
    with torch.device("cpu"), init_empty_weights(
        include_buffers=False
    ):
        model = AutoModelForCausalLM.from_config(
            config,
            dtype=_DTYPES[metadata["model_dtype"]],
            attn_implementation=attention,
            trust_remote_code=False,
        )

    # 先恢复量化层结构，再加载对应状态。
    _restore_uniform_layers(
        model,
        state_dict,
        metadata["layers"],
    )

    # 将已保存的张量接入模型，
    # 而不是复制到 meta 占位张量。
    model.load_state_dict(
        state_dict,
        strict=True,
        assign=True,
    )

    del state_dict

    # 恢复配置指定的 embedding/lm_head 权重共享关系。
    model.tie_weights()

    _check_materialized(model)

    generation_path = (
        checkpoint_dir / "generation_config.json"
    )

    if generation_path.is_file():
        model.generation_config = (
            GenerationConfig.from_pretrained(
                str(checkpoint_dir),
                local_files_only=True,
            )
        )

    model.config.use_cache = False
    model.eval()

    if freeze:
        model.requires_grad_(False)

    # 只移动设备，不整体转换浮点类型。
    model.to(device=target_device)

    return model, tokenizer